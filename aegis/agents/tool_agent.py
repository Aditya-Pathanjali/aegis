"""Generic tool-using specialist agent loop."""

from __future__ import annotations

import json
import time
from typing import TYPE_CHECKING, Callable, List, Optional, Set

from aegis.config import get_settings
from aegis.llm.pricing import sum_costs
from aegis.llm.types import (
    Block,
    LLMResponse,
    Message,
    StructuredResult,
    TextBlock,
    ToolResultBlock,
    ToolSpec,
    ToolUseBlock,
    Usage,
)
from aegis.models.llm_outputs import SpecialistOutput
from aegis.models.schemas import (
    AgentExecutionResult,
    AgentRole,
    EvidenceRef,
    ToolCallRecord,
)

if TYPE_CHECKING:
    from aegis.llm.base import LLMProvider
    from aegis.tools.registry import ToolRegistry


def run_tool_agent(
    llm_provider: LLMProvider,
    system_prompt: str,
    user_prompt: str,
    permitted_tool_names: List[str],
    tool_registry: ToolRegistry,
    role: AgentRole,
    subtask_id: str = "",
    step_limit: Optional[int] = None,
    on_tool_call: Optional[Callable[[ToolCallRecord], None]] = None,
) -> AgentExecutionResult:
    """
    Executes a multi-turn tool interaction loop:
    1. Loops with chat(tools=...) up to step_limit.
    2. Executes only permitted tools, capturing real tool calls.
    3. Feeds back tool results or parse errors as is_error blocks.
    4. Concludes with structured(schema=SpecialistOutput).
    5. Validates and drops fabricated evidence references, noting them in limitations.

    on_tool_call, when given, is called with each tool call record as soon as it finishes.
    """
    settings = get_settings()
    max_steps = step_limit if step_limit is not None else settings.agent_step_limit
    output_limit = settings.tool_output_limit

    # Prepare tool specifications
    tool_specs: List[ToolSpec] = []
    for tool_name in permitted_tool_names:
        tool = tool_registry.get_tool(tool_name)
        if tool:
            tool_specs.append(
                ToolSpec(
                    name=tool.name,
                    description=tool.description,
                    input_schema=tool.parameters,
                )
            )

    messages: List[Message] = [
        Message(role="user", content=[TextBlock(text=user_prompt)])
    ]

    total_in_tokens = 0
    total_out_tokens = 0
    total_calls = 0
    all_tool_records: List[ToolCallRecord] = []
    produced_chunk_ids: Set[str] = set()
    produced_tool_ids: Set[str] = set()
    call_costs: List[Optional[float]] = []

    def record(rec: ToolCallRecord) -> None:
        all_tool_records.append(rec)
        if on_tool_call is not None:
            on_tool_call(rec)

    t0 = time.perf_counter()

    step_limit_hit = False
    # Step limit loop
    for _ in range(max_steps):
        resp: LLMResponse = llm_provider.chat(
            messages=messages,
            tools=tool_specs,
            system=system_prompt,
        )
        total_calls += 1
        total_in_tokens += resp.usage.input_tokens
        total_out_tokens += resp.usage.output_tokens
        call_costs.append(resp.cost_usd)

        messages.append(Message(role="assistant", content=resp.content))

        tool_calls: List[ToolUseBlock] = resp.tool_calls
        if not tool_calls:
            # Model finished tool usage and provided text response
            break

        tool_result_blocks: List[Block] = []
        for tc in tool_calls:
            call_id = tc.id

            # Check for OpenAI parse errors
            if tc.parse_error or tc.name == "parse_error":
                err_msg = f"Tool call parameter parse error: {tc.parse_error or 'invalid arguments'}"
                tool_result_blocks.append(
                    ToolResultBlock(
                        tool_call_id=call_id,
                        content=err_msg,
                        is_error=True,
                    )
                )
                record(
                    ToolCallRecord(
                        call_id=call_id,
                        tool_name=tc.name,
                        arguments=tc.arguments,
                        output=None,
                        execution_time_ms=0.0,
                        success=False,
                        error=err_msg,
                    )
                )
                continue

            # Check tool permission
            if tc.name not in permitted_tool_names:
                err_msg = f"Permission Denied: Agent role '{role.value}' is not authorized to use tool '{tc.name}'."
                tool_result_blocks.append(
                    ToolResultBlock(
                        tool_call_id=call_id,
                        content=err_msg,
                        is_error=True,
                    )
                )
                record(
                    ToolCallRecord(
                        call_id=call_id,
                        tool_name=tc.name,
                        arguments=tc.arguments,
                        output=None,
                        execution_time_ms=0.0,
                        success=False,
                        error=err_msg,
                    )
                )
                continue

            # Execute permitted tool
            rec: ToolCallRecord = tool_registry.execute_tool(
                role=role,
                tool_name=tc.name,
                arguments=tc.arguments,
                call_id=call_id,
            )
            record(rec)

            if rec.success:
                # Only successful tool calls are eligible evidence references
                produced_tool_ids.add(call_id)
                # Harvest chunk IDs from RAG output
                if isinstance(rec.output, dict):
                    evidence_items = rec.output.get("evidence", [])
                    if isinstance(evidence_items, list):
                        for ev in evidence_items:
                            if isinstance(ev, dict) and "chunk_id" in ev:
                                produced_chunk_ids.add(str(ev["chunk_id"]))

                payload_str = (
                    json.dumps(rec.output, default=str)
                    if not isinstance(rec.output, str)
                    else rec.output
                )
                if len(payload_str) > output_limit:
                    payload_str = payload_str[:output_limit] + "\n[output truncated]"
                # The model never sees provider call IDs unless we print them; without
                # this it invents IDs like "sql_query_1" and every citation is dropped.
                tool_result_blocks.append(
                    ToolResultBlock(
                        tool_call_id=call_id,
                        content=f"[evidence_id: {call_id}]\n{payload_str}",
                        is_error=False,
                    )
                )
            else:
                tool_result_blocks.append(
                    ToolResultBlock(
                        tool_call_id=call_id,
                        content=rec.error or "Tool execution error",
                        is_error=True,
                    )
                )

        messages.append(Message(role="user", content=tool_result_blocks))
    else:
        # Loop exhausted all steps without model issuing final answer
        step_limit_hit = True

    # Conclude with structured schema output
    tool_names_by_id = {rec.call_id: rec.tool_name for rec in all_tool_records if rec.call_id}
    valid_id_lines = [f"- tool_call {cid} ({tool_names_by_id.get(cid, 'tool')})" for cid in sorted(produced_tool_ids)]
    valid_id_lines += [f"- chunk {cid}" for cid in sorted(produced_chunk_ids)]
    instruction_text = (
        "Please compile your final findings into the structured SpecialistOutput schema. "
        "Each finding must cite evidence by copying an ID exactly from this list "
        "(kind, then ref_id); any other ID is discarded:\n"
        + ("\n".join(valid_id_lines) if valid_id_lines else "- (none: no tool call succeeded, so findings cannot cite evidence)")
    )
    if messages[-1].role == "user":
        messages[-1].content.append(TextBlock(text=instruction_text))
    else:
        messages.append(Message(role="user", content=[TextBlock(text=instruction_text)]))

    struct_res: StructuredResult = llm_provider.structured(
        messages=messages,
        schema=SpecialistOutput,
        system=system_prompt,
    )
    total_calls += 1
    total_in_tokens += struct_res.usage.input_tokens
    total_out_tokens += struct_res.usage.output_tokens
    call_costs.append(struct_res.cost_usd)

    spec_output: SpecialistOutput = struct_res.value
    valid_limitations = list(spec_output.limitations)
    if step_limit_hit:
        valid_limitations.append(f"Step limit ({max_steps}) reached before tool execution completed.")

    # Validate evidence references: record every unverified or dropped reference into limitations
    for finding in spec_output.findings:
        valid_refs: List[EvidenceRef] = []
        for ref in finding.evidence:
            if ref.kind == "chunk" and ref.ref_id in produced_chunk_ids:
                valid_refs.append(ref)
            elif ref.kind in ("tool_call", "tool_output") and ref.ref_id in produced_tool_ids:
                valid_refs.append(EvidenceRef(kind="tool_call", ref_id=ref.ref_id))
            else:
                valid_limitations.append(
                    f"Dropped unverified evidence reference ({ref.kind}:{ref.ref_id}) for finding: {finding.statement[:80]}"
                )

        finding.evidence = valid_refs

    duration_sec = time.perf_counter() - t0
    cost_usd = sum_costs(call_costs)

    return AgentExecutionResult(
        subtask_id=subtask_id,
        agent_role=role,
        output_summary=spec_output.summary,
        findings=spec_output.findings,
        limitations=valid_limitations,
        detailed_findings=[f.statement for f in spec_output.findings],
        tool_calls=all_tool_records,
        execution_time_seconds=round(duration_sec, 3),
        usage=Usage(input_tokens=total_in_tokens, output_tokens=total_out_tokens),
        metadata={
            "attempts": struct_res.attempts,
            "model": struct_res.model,
            "cost_usd": cost_usd,
            "call_count": total_calls,
        },
    )
