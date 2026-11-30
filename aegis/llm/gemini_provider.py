"""Google Gemini adapter (google-genai SDK), conforming to the LLMProvider protocol.

Two Gemini rules shape this adapter:

* Gemini 3 and later return a *thought signature* with each function call, and the next
  request must send it back on that call or the API rejects it (HTTP 400). The signature is
  kept on `ToolUseBlock.signature` (base64) and attached again when the history is rebuilt.
* A function response must carry the name of the function it answers, so tool results are
  matched to their calls by ID.

For structured output the conversation is sent as plain text (tool calls and results written
out), so no function-call parts, signatures or tool declarations are involved in that request.
"""

from __future__ import annotations

import base64
import json
import logging
import time
import uuid
from typing import Any, Dict, List, Optional, Type, TypeVar

from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ValidationError

from aegis.config import Settings, get_settings
from aegis.llm.errors import LLMRequestError, StructuredOutputError
from aegis.llm.pricing import calculate_cost
from aegis.llm.ratelimit import pace
from aegis.llm.types import (
    LLMResponse,
    Message,
    StopReason,
    StructuredResult,
    TextBlock,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
    Usage,
)

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

PROVIDER = "gemini"
RETRYABLE_STATUS = [408, 429, 500, 502, 503, 504]


def _encode_signature(raw: Optional[bytes]) -> Optional[str]:
    return base64.b64encode(raw).decode("ascii") if raw else None


def _decode_signature(value: Optional[str]) -> Optional[bytes]:
    return base64.b64decode(value) if value else None


def _usage(resp: Any) -> Usage:
    meta = getattr(resp, "usage_metadata", None)
    if meta is None:
        return Usage()
    prompt = getattr(meta, "prompt_token_count", None) or 0
    # Thinking tokens are billed as output tokens but reported separately.
    output = (getattr(meta, "candidates_token_count", None) or 0) + (getattr(meta, "thoughts_token_count", None) or 0)
    return Usage(input_tokens=int(prompt), output_tokens=int(output))


def _response_text(resp: Any) -> str:
    """Joins the answer's text parts, skipping thought summaries."""
    parts = []
    for cand in (getattr(resp, "candidates", None) or [])[:1]:
        content = getattr(cand, "content", None)
        for p in (getattr(content, "parts", None) or []):
            if getattr(p, "text", None) and not getattr(p, "thought", False):
                parts.append(p.text)
    return "".join(parts)


class GeminiProvider:
    """Adapter for Google Gemini models conforming to the LLMProvider Protocol."""

    def __init__(
        self,
        model: str,
        api_key: str,
        settings: Optional[Settings] = None,
        client: Optional[Any] = None,
    ) -> None:
        self.model = model
        self.settings = settings or get_settings()
        if client is not None:
            self.client = client
        else:
            retries = max(0, int(self.settings.llm_max_retries))
            self.client = genai.Client(
                api_key=api_key,
                http_options=types.HttpOptions(
                    timeout=int(self.settings.llm_timeout_s * 1000),
                    # The free tier answers 429 when its per-minute limit is hit; back off and retry.
                    retry_options=types.HttpRetryOptions(
                        # Gemini asks for waits of up to about a minute after a 429: back off
                        # 4, 8, 16, 32, 60 s so one busy minute does not fail the run.
                        attempts=max(retries, 5) + 1,
                        initial_delay=4.0,
                        max_delay=60.0,
                        http_status_codes=RETRYABLE_STATUS,
                    ),
                ),
            )

    # ----- mapping ------------------------------------------------------------------------

    @staticmethod
    def _tool_names(messages: List[Message]) -> Dict[str, str]:
        return {b.id: b.name for m in messages for b in m.content if isinstance(b, ToolUseBlock)}

    def _map_messages(self, messages: List[Message]) -> List[types.Content]:
        names = self._tool_names(messages)
        contents: List[types.Content] = []
        for msg in messages:
            role = "model" if msg.role == "assistant" else "user"
            responses: List[types.Part] = []
            others: List[types.Part] = []
            for b in msg.content:
                if isinstance(b, TextBlock):
                    if b.text:
                        others.append(types.Part(text=b.text))
                elif isinstance(b, ToolUseBlock):
                    others.append(
                        types.Part(
                            function_call=types.FunctionCall(id=b.id, name=b.name, args=b.arguments or {}),
                            thought_signature=_decode_signature(b.signature),
                        )
                    )
                elif isinstance(b, ToolResultBlock):
                    key = "error" if b.is_error else "output"
                    responses.append(
                        types.Part(
                            function_response=types.FunctionResponse(
                                id=b.tool_call_id,
                                name=names.get(b.tool_call_id, "tool"),
                                response={key: b.content},
                            )
                        )
                    )
            # Function responses come first in their turn, in the order of the calls.
            parts = responses + others
            if parts:
                contents.append(types.Content(role=role, parts=parts))
        return contents

    @staticmethod
    def _flatten(messages: List[Message]) -> List[types.Content]:
        """The conversation as plain text, for requests that must not contain function calls."""
        contents: List[types.Content] = []
        for msg in messages:
            lines: List[str] = []
            for b in msg.content:
                if isinstance(b, TextBlock):
                    lines.append(b.text)
                elif isinstance(b, ToolUseBlock):
                    lines.append(f"[Tool call {b.id}: {b.name}({json.dumps(b.arguments, default=str)})]")
                elif isinstance(b, ToolResultBlock):
                    label = "Tool error" if b.is_error else "Tool result"
                    lines.append(f"[{label} for {b.tool_call_id}]\n{b.content}")
            text = "\n\n".join(line for line in lines if line)
            if text:
                role = "model" if msg.role == "assistant" else "user"
                contents.append(types.Content(role=role, parts=[types.Part(text=text)]))
        return contents

    @staticmethod
    def _map_tools(tools: Optional[List[ToolSpec]]) -> Optional[List[types.Tool]]:
        if not tools:
            return None
        declarations = [
            types.FunctionDeclaration(
                name=t.name,
                description=t.description,
                parameters_json_schema=t.input_schema or {"type": "object", "properties": {}},
            )
            for t in tools
        ]
        return [types.Tool(function_declarations=declarations)]

    @staticmethod
    def _stop_reason(finish_reason: Any, has_calls: bool) -> StopReason:
        if has_calls:
            return "tool_use"
        name = str(getattr(finish_reason, "name", finish_reason) or "").upper()
        if not name or "STOP" in name:
            return "end_turn"
        if "MAX_TOKENS" in name:
            return "max_tokens"
        return "other"

    def _raise(self, exc: errors.APIError) -> None:
        code = int(getattr(exc, "code", 0) or 0)
        message = str(getattr(exc, "message", "") or exc)
        if code == 429:
            message = f"Rate limit or free-tier quota reached (retried {self.settings.llm_max_retries} times). {message}"
        raise LLMRequestError(provider=PROVIDER, status_code=code or 500, message=message) from exc

    # ----- calls --------------------------------------------------------------------------

    def chat(
        self,
        messages: List[Message],
        system: Optional[str] = None,
        tools: Optional[List[ToolSpec]] = None,
        max_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> LLMResponse:
        config = types.GenerateContentConfig(
            system_instruction=system or None,
            max_output_tokens=max_tokens or self.settings.llm_max_output_tokens,
            temperature=temperature,
            tools=self._map_tools(tools),
            # Aegis runs the tools itself; never let the SDK call Python functions.
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        t0 = time.perf_counter()
        try:
            pace(self.settings.llm_requests_per_minute)
            resp = self.client.models.generate_content(
                model=self.model, contents=self._map_messages(messages), config=config
            )
        except errors.APIError as exc:
            self._raise(exc)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        text_parts: List[str] = []
        calls: List[ToolUseBlock] = []
        finish_reason = None
        candidates = getattr(resp, "candidates", None) or []
        if candidates:
            cand = candidates[0]
            finish_reason = getattr(cand, "finish_reason", None)
            content = getattr(cand, "content", None)
            for p in getattr(content, "parts", None) or []:
                fc = getattr(p, "function_call", None)
                if fc is not None:
                    calls.append(
                        ToolUseBlock(
                            id=getattr(fc, "id", None) or f"call_{uuid.uuid4().hex[:12]}",
                            name=fc.name,
                            arguments=dict(fc.args or {}),
                            signature=_encode_signature(getattr(p, "thought_signature", None)),
                        )
                    )
                elif getattr(p, "text", None) and not getattr(p, "thought", False):
                    text_parts.append(p.text)

        usage = _usage(resp)
        return LLMResponse(
            text="".join(text_parts) or None,
            tool_calls=calls,
            stop_reason=self._stop_reason(finish_reason, bool(calls)),
            usage=usage,
            model=self.model,
            latency_ms=round(latency_ms, 2),
            cost_usd=calculate_cost(self.model, usage.input_tokens, usage.output_tokens, self.settings.pricing_file),
        )

    def _structured_call(self, contents: List[types.Content], schema: Type[T], system: Optional[str], max_tokens: Optional[int]) -> Any:
        config = types.GenerateContentConfig(
            system_instruction=system or None,
            max_output_tokens=max_tokens or self.settings.llm_max_output_tokens,
            response_mime_type="application/json",
            response_schema=schema,
        )
        try:
            pace(self.settings.llm_requests_per_minute)
            return self.client.models.generate_content(model=self.model, contents=contents, config=config)
        except errors.APIError as exc:
            self._raise(exc)

    def structured(
        self,
        messages: List[Message],
        schema: Type[T],
        system: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> StructuredResult:
        contents = self._flatten(messages)
        t0 = time.perf_counter()
        resp_1 = self._structured_call(contents, schema, system, max_tokens)
        usage_1 = _usage(resp_1)
        cost_1 = calculate_cost(self.model, usage_1.input_tokens, usage_1.output_tokens, self.settings.pricing_file)
        raw_1 = _response_text(resp_1)
        try:
            value = schema.model_validate_json(raw_1)
            return StructuredResult(
                value=value,
                usage=usage_1,
                model=self.model,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                attempts=1,
                cost_usd=cost_1,
            )
        except (ValidationError, ValueError) as exc:
            error_1 = str(exc)
            logger.warning("Gemini structured output for %s failed validation; repairing once.", schema.__name__)

        repair = contents + [
            types.Content(role="model", parts=[types.Part(text=raw_1 or "(empty response)")]),
            types.Content(
                role="user",
                parts=[
                    types.Part(
                        text=(
                            f"That JSON failed validation:\n{error_1}\n\n"
                            "Return only valid JSON that matches the required schema exactly."
                        )
                    )
                ],
            ),
        ]
        resp_2 = self._structured_call(repair, schema, system, max_tokens)
        usage_2 = _usage(resp_2)
        cost_2 = calculate_cost(self.model, usage_2.input_tokens, usage_2.output_tokens, self.settings.pricing_file)
        raw_2 = _response_text(resp_2)
        total_usage = Usage(
            input_tokens=usage_1.input_tokens + usage_2.input_tokens,
            output_tokens=usage_1.output_tokens + usage_2.output_tokens,
        )
        try:
            value = schema.model_validate_json(raw_2)
        except (ValidationError, ValueError) as exc:
            raise StructuredOutputError(
                f"Gemini did not return valid {schema.__name__} after one repair attempt: {exc}", raw_text=raw_2
            ) from exc
        return StructuredResult(
            value=value,
            usage=total_usage,
            model=self.model,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            attempts=2,
            cost_usd=None if cost_1 is None or cost_2 is None else round(cost_1 + cost_2, 8),
        )
