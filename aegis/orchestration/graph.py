"""Aegis multi-agent workflow, built as a LangGraph StateGraph."""

from __future__ import annotations

import logging
import time
import uuid
from datetime import UTC, datetime
from typing import Any, Callable, Dict, List, Optional, Union, cast

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from aegis.agents.data_analyst import DataAnalystAgent
from aegis.agents.planner import PlannerAgent
from aegis.agents.research import ResearchAgent
from aegis.agents.synthesizer import SynthesizerAgent
from aegis.agents.verification import VerificationAgent
from aegis.llm import LLMProvider, get_llm_provider
from aegis.models.schemas import (
    AgentRole,
    HumanApprovalRequest,
    TaskStatus,
    ToolCallRecord,
    TraceEvent,
    VerificationMetrics,
    VerificationResult,
)
from aegis.orchestration.router import route_after_human_gate, route_next_subtask
from aegis.orchestration.serialization import get_checkpointer_serializer
from aegis.orchestration.state import AegisState
from aegis.tools.registry import ToolRegistry, get_tool_registry

logger = logging.getLogger(__name__)

# A person may send a report back for re-analysis at most this many times per run.
MAX_REANALYSES = 3


def _dataset_overview(dataset_content: Optional[str]) -> Optional[str]:
    """Describes the uploaded dataset without pasting it into the prompt.

    Agents read the data through describe_dataset and sql_query. Pasting the raw CSV cost
    ~120K input tokens per LLM call on the 5-engine C-MAPSS sample and let agents "manually
    inspect" rows instead of running tools whose outputs can be cited.
    """
    if not dataset_content:
        return None
    lines = [line for line in dataset_content.splitlines() if line.strip()]
    # Capped so a single-line JSON payload can't smuggle the whole dataset back in.
    header = lines[0][:2000] if lines else ""
    return (
        f"A dataset is loaded as SQL table `dataset` ({max(len(lines) - 1, 0)} rows; "
        f"columns: {header}). Its rows are not included in this prompt: use the tools to read them."
    )


def _usage_fields(result: Any) -> Dict[str, Any]:
    """Token, cost and model fields for a trace event, from a StructuredResult-like object."""
    if result is None:
        return {}
    return {
        "input_tokens": result.usage.input_tokens,
        "output_tokens": result.usage.output_tokens,
        "token_usage": result.usage.input_tokens + result.usage.output_tokens,
        "cost_usd": result.cost_usd,
        "model": result.model,
        "call_count": 1,
    }


def _tool_call_summary(record: ToolCallRecord) -> Dict[str, Any]:
    """Short description of a tool call result for the live timeline."""
    summary: Dict[str, Any] = {}
    out = record.output
    if isinstance(out, dict):
        if "row_count" in out:
            summary["row_count"] = out.get("row_count")
            summary["truncated"] = bool(out.get("truncated"))
        if "evidence_count" in out:
            summary["evidence_count"] = out.get("evidence_count")
        if record.tool_name == "describe_dataset" and "columns" in out:
            summary["column_count"] = len(out.get("columns") or [])
    return summary


class AegisOrchestrator:
    """
    Compiles and runs the LangGraph workflow:

        planner -> specialist (one subtask at a time) -> verification -> synthesizer -> human gate

    The human gate pauses the graph (LangGraph `interrupt`) when the run asks for approval or
    verification found problems; `resume()` continues it with the person's decision.
    """

    def __init__(
        self,
        llm_provider: Optional[LLMProvider] = None,
        tool_registry: Optional[ToolRegistry] = None,
        trace_callback: Optional[Callable[[TraceEvent], None]] = None,
        task_context: Optional[Any] = None,
        checkpointer: Optional[Any] = None,
    ):
        self.llm = llm_provider or get_llm_provider()
        self.task_context = task_context
        if tool_registry is not None:
            self.tool_registry = tool_registry
        elif task_context is not None:
            self.tool_registry = ToolRegistry.from_context(task_context)
        else:
            self.tool_registry = get_tool_registry()
        self.trace_callback = trace_callback
        self.checkpointer = checkpointer or MemorySaver(serde=get_checkpointer_serializer())

        self.planner_agent = PlannerAgent(llm_provider=self.llm, tool_registry=self.tool_registry)
        self.research_agent = ResearchAgent(llm_provider=self.llm, tool_registry=self.tool_registry)
        self.data_analyst_agent = DataAnalystAgent(llm_provider=self.llm, tool_registry=self.tool_registry)
        self.verification_agent = VerificationAgent(llm_provider=self.llm, tool_registry=self.tool_registry)
        self.synthesizer_agent = SynthesizerAgent(llm_provider=self.llm, tool_registry=self.tool_registry)

        self.graph = self._build_graph()

    def _log_trace(
        self,
        state: AegisState,
        agent_role: Optional[AgentRole],
        event_type: str,
        message: str,
        details: Optional[Dict[str, Any]] = None,
        duration_ms: float = 0.0,
        token_usage: int = 0,
        cost_usd: Optional[float] = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        call_count: int = 0,
        model: Optional[str] = None,
    ) -> TraceEvent:
        event = TraceEvent(
            event_id=uuid.uuid4().hex[:12],
            task_id=state.get("task_id", "unknown"),
            agent_role=agent_role,
            event_type=event_type,
            message=message,
            details=details or {},
            duration_ms=round(duration_ms, 2),
            token_usage=token_usage,
            estimated_cost_usd=cost_usd,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            call_count=call_count,
            model=model,
        )
        if state.get("trace_events") is None:
            state["trace_events"] = []
        state["trace_events"].append(event)

        if self.trace_callback:
            self.trace_callback(event)
        return event

    def _planner_node(self, state: AegisState) -> dict:
        t0 = time.perf_counter()
        query = state["query"]
        has_dataset = state.get("has_dataset", False)
        feedback = state.get("human_feedback") or None

        self._log_trace(
            state=state,
            agent_role=AgentRole.PLANNER,
            event_type="agent_start",
            message="Planner is splitting the question into subtasks."
            + (" It is using your feedback." if feedback else ""),
        )

        plan = self.planner_agent.execute(
            query=query,
            has_dataset=has_dataset,
            dataset_info={"name": state.get("dataset_name")} if has_dataset else None,
            feedback=feedback,
        )

        struct_res = getattr(self.planner_agent, "last_structured_result", None)
        usage = _usage_fields(struct_res)
        if usage:
            usage["call_count"] = getattr(self.planner_agent, "last_call_count", 1)
        self._log_trace(
            state=state,
            agent_role=AgentRole.PLANNER,
            event_type="agent_finish",
            message=f"Planner created {len(plan.subtasks)} subtask(s).",
            details={
                "objective": plan.objective,
                "subtasks": [
                    {
                        "id": st.id,
                        "title": st.title or st.description,
                        "role": st.role.value,
                        "tools": list(st.tools),
                        "depends_on": list(st.depends_on),
                    }
                    for st in plan.subtasks
                ],
            },
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            **usage,
        )

        return {
            "plan": plan,
            "current_subtask_index": 0,
            "specialist_results": {},
            "verification_result": None,
            "final_report": None,
            "status": TaskStatus.EXECUTING,
            "trace_events": state.get("trace_events", []),
        }

    def _specialist_node(self, state: AegisState) -> dict:
        t0 = time.perf_counter()
        plan = state["plan"]
        idx = state.get("current_subtask_index", 0)
        if not plan or idx >= len(plan.subtasks):
            return {}

        existing = state.get("specialist_results")
        if isinstance(existing, dict):
            specialist_dict = dict(existing)
        elif isinstance(existing, list):
            specialist_dict = {r.subtask_id: r for r in existing}
        else:
            specialist_dict = {}

        subtask = plan.subtasks[idx]
        agent_role = subtask.assigned_agent
        role_name = "Data analyst" if agent_role == AgentRole.DATA_ANALYST else "Researcher"

        self._log_trace(
            state=state,
            agent_role=agent_role,
            event_type="agent_start",
            message=f"{role_name} started: {subtask.title or subtask.description}",
            details={"subtask_id": subtask.id, "required_tools": subtask.required_tools},
        )

        upstream_parts: List[str] = []
        for dep_id in subtask.depends_on:
            past_res = specialist_dict.get(dep_id)
            if past_res:
                finding_lines = "\n".join(f"- {f.statement}" for f in past_res.findings)
                upstream_parts.append(
                    f"Subtask '{dep_id}' output:\nSummary: {past_res.output_summary}\nFindings:\n{finding_lines}"
                )

        dataset_text = state.get("dataset_summary") or _dataset_overview(state.get("dataset_content"))
        context = {
            "content": dataset_text,
            "upstream_context": "\n\n".join(upstream_parts),
            "feedback": state.get("human_feedback") or "",
        }

        def on_tool_call(record: ToolCallRecord) -> None:
            self._log_trace(
                state=state,
                agent_role=agent_role,
                event_type="tool_call",
                message=f"{role_name} ran {record.tool_name}"
                + ("" if record.success else f" (failed: {(record.error or '')[:120]})"),
                details={
                    "subtask_id": subtask.id,
                    "call_id": record.call_id,
                    "tool_name": record.tool_name,
                    "arguments": record.arguments,
                    "success": record.success,
                    "error": record.error,
                    **_tool_call_summary(record),
                },
                duration_ms=record.execution_time_ms,
            )

        if agent_role == AgentRole.DATA_ANALYST:
            result = self.data_analyst_agent.execute(subtask=subtask, context=context, on_tool_call=on_tool_call)
        else:
            result = self.research_agent.execute(subtask=subtask, context=context, on_tool_call=on_tool_call)

        subtask.status = "completed"
        subtask.output = result.output_summary
        subtask.tool_calls = result.tool_calls
        specialist_dict[subtask.id] = result

        in_tok = result.usage.input_tokens if result.usage else 0
        out_tok = result.usage.output_tokens if result.usage else 0
        meta = result.metadata or {}
        self._log_trace(
            state=state,
            agent_role=agent_role,
            event_type="agent_finish",
            message=f"{role_name} finished with {len(result.findings)} finding(s).",
            details={
                "subtask_id": subtask.id,
                "findings_count": len(result.findings),
                "summary": result.output_summary,
            },
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            token_usage=in_tok + out_tok,
            cost_usd=meta.get("cost_usd"),
            input_tokens=in_tok,
            output_tokens=out_tok,
            call_count=meta.get("call_count", 1),
            model=meta.get("model"),
        )

        return {
            "specialist_results": specialist_dict,
            "current_subtask_index": idx + 1,
            "trace_events": state.get("trace_events", []),
        }

    def _verification_node(self, state: AegisState) -> dict:
        t0 = time.perf_counter()
        results = state.get("specialist_results", {})

        if state.get("verify_claims", True) is False:
            # Evaluation baseline: every claim goes to the writer without being checked.
            values = results.values() if isinstance(results, dict) else results
            total = sum(len(r.findings) for r in values)
            self._log_trace(
                state=state,
                agent_role=AgentRole.VERIFICATION,
                event_type="verify",
                message=f"Verifier is off for this run: {total} claim(s) go to the writer unchecked.",
                details={"skipped": True, "claims": total},
            )
            skipped = VerificationResult(
                status="skipped",
                metrics=VerificationMetrics(),
                audit_notes="Verification was turned off for this run.",
            )
            return {
                "verification_result": skipped,
                "status": TaskStatus.VERIFYING,
                "trace_events": state.get("trace_events", []),
            }

        self._log_trace(
            state=state,
            agent_role=AgentRole.VERIFICATION,
            event_type="agent_start",
            message="Verifier is checking every claim against the query results and documents it cites.",
        )

        v_res = self.verification_agent.execute(specialist_results=results, original_query=state.get("query", ""))

        m = v_res.metrics
        v_in = v_res.usage.input_tokens if v_res.usage else 0
        v_out = v_res.usage.output_tokens if v_res.usage else 0
        meta = v_res.metadata or {}
        self._log_trace(
            state=state,
            agent_role=AgentRole.VERIFICATION,
            event_type="verify",
            message=(
                f"Verifier kept {m.supported} of {len(v_res.claims)} claim(s) "
                f"and rejected {len(v_res.claims) - m.supported}."
            ),
            details=m.model_dump(),
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            token_usage=v_in + v_out,
            cost_usd=meta.get("cost_usd"),
            input_tokens=v_in,
            output_tokens=v_out,
            call_count=meta.get("call_count", 0),
            model=meta.get("model"),
        )

        return {
            "verification_result": v_res,
            "status": TaskStatus.VERIFYING,
            "trace_events": state.get("trace_events", []),
        }

    def _synthesizer_node(self, state: AegisState) -> dict:
        t0 = time.perf_counter()
        self._log_trace(
            state=state,
            agent_role=AgentRole.SYNTHESIZER,
            event_type="agent_start",
            message="Writer is drafting the report from the verified claims.",
        )

        v_res = state.get("verification_result")
        if v_res is None:
            raise RuntimeError("verification_result is missing; verification_node must run before synthesizer_node")

        report = self.synthesizer_agent.execute(
            task_id=state["task_id"],
            query=state["query"],
            specialist_results=state.get("specialist_results", {}),
            verification_result=v_res,
            trace_events=state.get("trace_events", []),
            retries_count=state.get("retry_count", 0),
        )

        s_res = getattr(self.synthesizer_agent, "last_structured_result", None)
        synth_event = self._log_trace(
            state=state,
            agent_role=AgentRole.SYNTHESIZER,
            event_type="agent_finish",
            message=f"Report ready: {report.title}",
            details={"title": report.title},
            duration_ms=(time.perf_counter() - t0) * 1000.0,
            **_usage_fields(s_res),
        )
        if synth_event not in report.agent_execution_trace:
            report.agent_execution_trace.append(synth_event)

        return {
            "final_report": report,
            "status": TaskStatus.EXECUTING,
            "trace_events": state.get("trace_events", []),
        }

    @staticmethod
    def gate_reasons(state: AegisState) -> List[str]:
        """Why this run needs a person's sign-off; empty when it can finish on its own."""
        reasons: List[str] = []
        if state.get("require_human_approval", False):
            reasons.append("You asked to approve the report before it is final.")
        v_res = state.get("verification_result")
        if v_res is None or v_res.status == "skipped":
            return reasons
        m = v_res.metrics
        if not v_res.claims:
            reasons.append("The verifier had no claims to check, so nothing in the report is verified.")
        if m.contradicted > 0:
            reasons.append(f"The verifier found {m.contradicted} claim(s) contradicted by the evidence.")
        if m.supported_ratio is not None and m.supported_ratio < 0.8:
            reasons.append(f"Only {m.supported_ratio:.0%} of claims could be verified (below 80%).")
        return reasons

    def _human_gate_node(self, state: AegisState) -> dict:
        reasons = self.gate_reasons(state)
        if not reasons:
            return {"status": TaskStatus.COMPLETED, "trace_events": state.get("trace_events", [])}

        v_res = state.get("verification_result")
        checked = v_res is not None and v_res.status != "skipped"
        ratio = v_res.metrics.supported_ratio if checked else None
        contradicted = v_res.metrics.contradicted if checked else 0
        if contradicted > 0 or (checked and not v_res.claims) or (ratio is not None and ratio < 0.5):
            risk_level = "high"
        elif ratio is not None and ratio < 0.8:
            risk_level = "medium"
        else:
            risk_level = "low"

        report = state.get("final_report")
        approval_req = HumanApprovalRequest(
            task_id=state["task_id"],
            required=True,
            status="pending",
            reason=" ".join(reasons),
            summary=report.title if report else None,
            risk_level=risk_level,
            proposed_actions=list(report.executive_summary.actionable_recommendations) if report else [],
            required_action="Approve the report, reject it, or send it back with feedback.",
        )

        self._log_trace(
            state=state,
            agent_role=None,
            event_type="human_gate",
            message="Waiting for your review. " + " ".join(reasons),
            details=approval_req.model_dump(mode="json"),
        )

        decision = interrupt(approval_req.model_dump(mode="json"))

        if isinstance(decision, str):
            action, feedback = decision, None
        elif isinstance(decision, dict):
            action, feedback = decision.get("action", ""), decision.get("feedback")
        else:
            action, feedback = getattr(decision, "action", ""), getattr(decision, "feedback", None)
        action = getattr(action, "value", action)
        feedback = (feedback or "").strip() or None

        approval_req.feedback = feedback
        approval_req.decided_at = datetime.now(UTC)

        if action == "request_reanalysis":
            approval_req.status = "revision_requested"
            retry_count = state.get("retry_count", 0) + 1
            self._log_trace(
                state=state,
                agent_role=None,
                event_type="human_gate_resume",
                message="You sent the report back for re-analysis"
                + (f": “{feedback}”" if feedback else "."),
                details={"action": action, "feedback": feedback, "retry_count": retry_count},
            )
            return {
                "human_approval": approval_req,
                "status": TaskStatus.RETRYING,
                "retry_count": retry_count,
                "human_feedback": feedback,
                "specialist_results": {},
                "trace_events": state.get("trace_events", []),
            }

        if action == "approve":
            approval_req.status = "approved"
            message, status = "You approved the report.", TaskStatus.COMPLETED
        elif action == "reject":
            approval_req.status = "rejected"
            message, status = "You rejected the report.", TaskStatus.REJECTED
        else:
            raise ValueError(f"Unknown approval action: {action!r}")

        self._log_trace(
            state=state,
            agent_role=None,
            event_type="human_gate_resume",
            message=message + (f" Note: “{feedback}”" if feedback else ""),
            details={"action": action, "feedback": feedback},
        )
        return {
            "human_approval": approval_req,
            "status": status,
            "trace_events": state.get("trace_events", []),
        }

    def _build_graph(self) -> Any:
        workflow = StateGraph(AegisState)

        workflow.add_node("planner_node", self._planner_node)
        workflow.add_node("specialist_node", self._specialist_node)
        workflow.add_node("verification_node", self._verification_node)
        workflow.add_node("synthesizer_node", self._synthesizer_node)
        workflow.add_node("human_gate_node", self._human_gate_node)

        subtask_routes = {"specialist_node": "specialist_node", "verification_node": "verification_node"}
        workflow.add_edge(START, "planner_node")
        workflow.add_conditional_edges("planner_node", route_next_subtask, subtask_routes)
        workflow.add_conditional_edges("specialist_node", route_next_subtask, subtask_routes)
        workflow.add_edge("verification_node", "synthesizer_node")
        workflow.add_edge("synthesizer_node", "human_gate_node")
        workflow.add_conditional_edges(
            "human_gate_node",
            route_after_human_gate,
            {"planner_node": "planner_node", "__end__": END},
        )

        return workflow.compile(checkpointer=self.checkpointer)

    def _stream(
        self,
        graph_input: Any,
        config: Dict[str, Any],
        current_state: Dict[str, Any],
        on_node_finish: Optional[Callable[[AegisState], None]],
    ) -> AegisState:
        for event in self.graph.stream(graph_input, config=config):
            if isinstance(event, dict):
                for node_name, node_update in event.items():
                    if node_name == "__interrupt__":
                        current_state["status"] = TaskStatus.WAITING_APPROVAL
                        for intr in node_update:
                            if hasattr(intr, "value") and isinstance(intr.value, dict):
                                current_state["human_approval"] = HumanApprovalRequest.model_validate(intr.value)
                    elif isinstance(node_update, dict):
                        current_state.update(node_update)
            if on_node_finish:
                on_node_finish(cast(AegisState, current_state))
        return cast(AegisState, current_state)

    def run(
        self,
        initial_state: AegisState,
        on_node_finish: Optional[Callable[[AegisState], None]] = None,
    ) -> AegisState:
        """Runs the workflow until it finishes or pauses at the human gate."""
        task_id = initial_state.get("task_id", "default")
        config = {"configurable": {"thread_id": task_id}}
        return self._stream(initial_state, config, dict(initial_state), on_node_finish)

    def resume(
        self,
        task_id: str,
        decision: Union[str, Dict[str, Any]],
        on_node_finish: Optional[Callable[[AegisState], None]] = None,
    ) -> AegisState:
        """Continues a run paused at the human gate with the person's decision."""
        config = {"configurable": {"thread_id": task_id}}
        snapshot = self.graph.get_state(config)
        if not snapshot.values:
            # Fail closed: without the checkpoint there is nothing to resume.
            raise RuntimeError(f"No checkpoint found for task '{task_id}'; cannot resume.")
        return self._stream(Command(resume=decision), config, dict(snapshot.values), on_node_finish)
