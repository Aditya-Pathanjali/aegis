"""Gemini adapter tests with a fake client that returns real google-genai response objects."""

from __future__ import annotations

import base64
from typing import Any, List

import pytest
from google.genai import errors, types

from aegis.config import Settings
from aegis.llm import LLMNotConfiguredError, get_llm_provider
from aegis.llm.errors import LLMRequestError, StructuredOutputError
from aegis.llm.gemini_provider import GeminiProvider
from aegis.llm.types import Message, TextBlock, ToolResultBlock, ToolSpec
from aegis.models.llm_outputs import JudgeVerdict

MODEL = "gemini-3.5-flash-lite"
SQL_TOOL = ToolSpec(
    name="sql_query",
    description="Run read-only SQL.",
    input_schema={"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]},
)


def _response(parts: List[types.Part], prompt: int = 100, output: int = 20, thoughts: int = 5) -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[
            types.Candidate(content=types.Content(role="model", parts=parts), finish_reason=types.FinishReason.STOP)
        ],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=prompt, candidates_token_count=output, thoughts_token_count=thoughts
        ),
    )


class _Models:
    def __init__(self, replies: List[Any]):
        self.replies = list(replies)
        self.requests: List[dict] = []

    def generate_content(self, model: str, contents: Any, config: Any) -> Any:
        self.requests.append({"model": model, "contents": contents, "config": config})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class FakeClient:
    def __init__(self, replies: List[Any]):
        self.models = _Models(replies)


def _provider(replies: List[Any]) -> tuple[GeminiProvider, FakeClient]:
    client = FakeClient(replies)
    return GeminiProvider(model=MODEL, api_key="unused", settings=Settings(), client=client), client


def test_tool_call_keeps_thought_signature_and_sends_it_back():
    signature = b"\x01opaque-signature\xff"
    call_part = types.Part(
        function_call=types.FunctionCall(id="fc-1", name="sql_query", args={"sql": "SELECT 1"}),
        thought_signature=signature,
    )
    provider, client = _provider([_response([call_part]), _response([types.Part(text="Engine 20.")])])

    first = provider.chat([Message(role="user", content=[TextBlock(text="Which engine?")])], system="Be precise.", tools=[SQL_TOOL])

    assert first.stop_reason == "tool_use"
    call = first.tool_calls[0]
    assert (call.id, call.name, call.arguments) == ("fc-1", "sql_query", {"sql": "SELECT 1"})
    assert base64.b64decode(call.signature) == signature
    assert first.usage.input_tokens == 100 and first.usage.output_tokens == 25  # thinking tokens count as output
    assert first.cost_usd == 0.0
    config = client.models.requests[0]["config"]
    assert config.system_instruction == "Be precise."
    assert config.automatic_function_calling.disable is True
    assert config.tools[0].function_declarations[0].name == "sql_query"

    history = [
        Message(role="user", content=[TextBlock(text="Which engine?")]),
        Message(role="assistant", content=first.content),
        Message(role="user", content=[ToolResultBlock(tool_call_id="fc-1", content='{"rows": [[20]]}')]),
    ]
    second = provider.chat(history, tools=[SQL_TOOL])
    assert second.text == "Engine 20." and second.stop_reason == "end_turn"

    sent = client.models.requests[1]["contents"]
    model_turn, tool_turn = sent[1], sent[2]
    assert model_turn.role == "model"
    sent_call = model_turn.parts[0]
    assert sent_call.function_call.id == "fc-1"
    assert sent_call.thought_signature == signature
    assert tool_turn.role == "user"
    fr = tool_turn.parts[0].function_response
    assert (fr.id, fr.name, fr.response) == ("fc-1", "sql_query", {"output": '{"rows": [[20]]}'})


def test_tool_errors_and_trailing_text_in_the_same_turn():
    from aegis.llm.types import ToolUseBlock

    provider, client = _provider([_response([types.Part(text="ok")])])

    history = [
        Message(role="user", content=[TextBlock(text="q")]),
        Message(role="assistant", content=[ToolUseBlock(id="c1", name="sql_query", arguments={"sql": "bad"})]),
        Message(
            role="user",
            content=[ToolResultBlock(tool_call_id="c1", content="syntax error", is_error=True), TextBlock(text="Now summarise.")],
        ),
    ]
    provider.chat(history, tools=[SQL_TOOL])
    last = client.models.requests[0]["contents"][2]
    assert last.parts[0].function_response.response == {"error": "syntax error"}
    assert last.parts[1].text == "Now summarise."
    # A call recorded without a signature is sent without one.
    assert client.models.requests[0]["contents"][1].parts[0].thought_signature is None


def test_thought_parts_are_not_returned_as_answer_text():
    provider, _ = _provider([_response([types.Part(text="thinking...", thought=True), types.Part(text="Answer.")])])
    resp = provider.chat([Message(role="user", content=[TextBlock(text="q")])])
    assert resp.text == "Answer."


def test_structured_output_sends_plain_text_history():
    from aegis.llm.types import ToolUseBlock

    verdict = '{"verdict": "supported", "quote_span": "48.3", "rationale": "matches"}'
    provider, client = _provider([_response([types.Part(text=verdict)])])
    history = [
        Message(role="user", content=[TextBlock(text="Check the claim.")]),
        Message(role="assistant", content=[ToolUseBlock(id="c1", name="sql_query", arguments={"sql": "SELECT 1"}, signature="c2ln")]),
        Message(role="user", content=[ToolResultBlock(tool_call_id="c1", content="[evidence_id: c1]\n48.3")]),
    ]
    result = provider.structured(history, schema=JudgeVerdict, system="Judge.")

    assert isinstance(result.value, JudgeVerdict) and result.value.quote_span == "48.3"
    assert result.attempts == 1 and result.cost_usd == 0.0
    req = client.models.requests[0]
    assert req["config"].response_mime_type == "application/json"
    assert req["config"].response_schema is JudgeVerdict
    for content in req["contents"]:
        for part in content.parts:
            assert part.function_call is None and part.function_response is None
    flat = "\n".join(p.text for c in req["contents"] for p in c.parts)
    assert "[Tool call c1: sql_query" in flat and "[evidence_id: c1]" in flat


def test_structured_output_repairs_once_then_fails():
    good = '{"verdict": "not_enough_info"}'
    provider, client = _provider([_response([types.Part(text="not json")]), _response([types.Part(text=good)])])
    result = provider.structured([Message(role="user", content=[TextBlock(text="q")])], schema=JudgeVerdict)
    assert result.attempts == 2 and result.value.verdict == "not_enough_info"
    assert result.usage.input_tokens == 200
    assert "failed validation" in client.models.requests[1]["contents"][-1].parts[0].text

    provider, _ = _provider([_response([types.Part(text="no")]), _response([types.Part(text="still no")])])
    with pytest.raises(StructuredOutputError):
        provider.structured([Message(role="user", content=[TextBlock(text="q")])], schema=JudgeVerdict)


def test_quota_error_becomes_request_error():
    quota = errors.ClientError(429, {"error": {"code": 429, "message": "Quota exceeded", "status": "RESOURCE_EXHAUSTED"}})
    provider, _ = _provider([quota])
    with pytest.raises(LLMRequestError) as info:
        provider.chat([Message(role="user", content=[TextBlock(text="q")])])
    assert info.value.status_code == 429
    assert "free-tier quota" in str(info.value)


def test_factory_builds_gemini_provider(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(LLMNotConfiguredError, match="GEMINI_API_KEY"):
        get_llm_provider(Settings(provider="gemini", model=MODEL))

    monkeypatch.setenv("GEMINI_API_KEY", "test-key-not-real")
    provider = get_llm_provider(Settings(provider="gemini", model=MODEL))
    assert isinstance(provider, GeminiProvider)
    assert provider.model == MODEL


def test_request_pacer_holds_to_the_per_minute_limit():
    from aegis.llm.ratelimit import RequestPacer

    now = [0.0]
    slept: list = []

    def sleep(s: float) -> None:
        slept.append(s)
        now[0] += s

    pacer = RequestPacer(3, clock=lambda: now[0], sleep=sleep)
    assert [pacer.wait() for _ in range(3)] == [0.0, 0.0, 0.0]
    waited = pacer.wait()  # the 4th request in the same minute waits for the first to age out
    assert waited == pytest.approx(60.05, abs=0.01)
    assert now[0] == pytest.approx(60.05, abs=0.01)
