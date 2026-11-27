"""Workflow tests for the LangGraph orchestrator with a scripted fake LLM and real tools."""

from __future__ import annotations

from typing import Any, List

import pandas as pd
import pytest

from aegis.agents.verification import JudgeVerdict
from aegis.models.llm_outputs import AgentRole as PlanRole
from aegis.models.llm_outputs import PlannedSubtask, PlanOutput
from aegis.models.schemas import (
    EvidenceRef,
    Finding,
    SpecialistOutput,
    SynthesizerOutput,
    TaskStatus,
    TraceEvent,
)
from aegis.orchestration.graph import AegisOrchestrator
from aegis.tools.context import TaskContext
from tests.fakes import FakeLLM, fake_text, fake_tool_call

FLEET = pd.DataFrame(
    {
        "unit_number": [1, 1, 2, 2],
        "time_cycles": [1, 2, 1, 2],
        "sensor_11": [47.2, 47.5, 47.9, 48.3],
    }
)


def _plan(objective: str = "Rank engines by degradation") -> PlanOutput:
    return PlanOutput(
        objective=objective,
        subtasks=[
            PlannedSubtask(id="st-data", description="Find the engine with the highest sensor_11", role=PlanRole.DATA_ANALYST, tools=["sql_query"]),
        ],
    )


def _data_agent_turns(call_id: str = "call-sql-1", statement: str = "Engine 2 has the highest last sensor_11 reading of 48.3.") -> List[Any]:
    return [
        fake_tool_call(
            name="sql_query",
            args={"sql": "SELECT unit_number, MAX(sensor_11) AS s11 FROM dataset GROUP BY unit_number ORDER BY s11 DESC"},
            tool_call_id=call_id,
        ),
        fake_text("Engine 2 is highest."),
        SpecialistOutput(
            summary="Engine 2 shows the strongest sensor_11 rise.",
            findings=[Finding(statement=statement, evidence=[EvidenceRef(kind="tool_call", ref_id=call_id)])],
        ),
    ]


def _report(title: str = "Inspection priority") -> SynthesizerOutput:
    return SynthesizerOutput(
        title=title,
        final_finding="Inspect engine 2 first.",
        actionable_recommendations=["Schedule a borescope inspection of engine 2."],
    )


def _orchestrator(responses: List[Any], events: List[TraceEvent] | None = None) -> tuple[AegisOrchestrator, FakeLLM]:
    llm = FakeLLM(responses=responses)
    ctx = TaskContext(dataset=FLEET, task_id="t")
    sink = events if events is not None else []
    return AegisOrchestrator(llm_provider=llm, task_context=ctx, trace_callback=sink.append), llm


def _state(**overrides: Any) -> dict:
    state = {
        "task_id": "run-test",
        "query": "Which engine should we inspect first?",
        "has_dataset": True,
        "dataset_summary": "A dataset is loaded as SQL table `dataset` (4 rows).",
        "require_human_approval": False,
        "verify_claims": True,
        "retry_count": 0,
    }
    state.update(overrides)
    return state


def test_complete_run_without_gate():
    supported = JudgeVerdict(verdict="supported", quote_span="48.3", rationale="SQL output shows 48.3")
    events: List[TraceEvent] = []
    orch, llm = _orchestrator([_plan(), *_data_agent_turns(), supported, _report()], events)

    result = orch.run(_state())

    assert result["status"] == TaskStatus.COMPLETED
    assert result["final_report"].title == "Inspection priority"
    v_res = result["verification_result"]
    assert v_res.metrics.supported == 1 and len(v_res.claims) == 1
    assert llm.responses == []  # every scripted call was used, no more

    # The SQL call is reported live, between the analyst starting and finishing.
    kinds = [(e.event_type, e.agent_role.value if e.agent_role else None) for e in events]
    start = kinds.index(("agent_start", "data_analyst"))
    tool = kinds.index(("tool_call", "data_analyst"))
    finish = kinds.index(("agent_finish", "data_analyst"))
    assert start < tool < finish
    tool_event = events[tool]
    assert tool_event.details["call_id"] == "call-sql-1"
    assert tool_event.details["row_count"] == 2
    assert tool_event.details["success"] is True


def test_requested_approval_pauses_then_approve_completes():
    supported = JudgeVerdict(verdict="supported", quote_span="48.3")
    orch, _ = _orchestrator([_plan(), *_data_agent_turns(), supported, _report()])

    paused = orch.run(_state(require_human_approval=True))
    assert paused["status"] == TaskStatus.WAITING_APPROVAL
    approval = paused["human_approval"]
    assert approval.status == "pending"
    assert approval.risk_level == "low"
    assert approval.proposed_actions == ["Schedule a borescope inspection of engine 2."]

    done = orch.resume("run-test", {"action": "approve", "feedback": "Looks right."})
    assert done["status"] == TaskStatus.COMPLETED
    assert done["human_approval"].status == "approved"
    assert done["human_approval"].feedback == "Looks right."


def test_reject_ends_run_as_rejected():
    supported = JudgeVerdict(verdict="supported", quote_span="48.3")
    orch, _ = _orchestrator([_plan(), *_data_agent_turns(), supported, _report()])
    orch.run(_state(require_human_approval=True))
    done = orch.resume("run-test", {"action": "reject"})
    assert done["status"] == TaskStatus.REJECTED


def test_reanalysis_feedback_reaches_planner_and_specialists():
    supported = JudgeVerdict(verdict="supported", quote_span="48.3")
    feedback = "Also compare against the fleet average."
    orch, llm = _orchestrator(
        [
            _plan(), *_data_agent_turns(), supported, _report(),
            _plan("Rank engines and compare to fleet average"), *_data_agent_turns("call-sql-2"), supported, _report("Second report"),
        ]
    )
    orch.run(_state(require_human_approval=True))
    calls_before = len(llm.calls)

    again = orch.resume("run-test", {"action": "request_reanalysis", "feedback": feedback})

    # It pauses again (approval is still required) with a new report built from a new plan.
    assert again["status"] == TaskStatus.WAITING_APPROVAL
    assert again["final_report"].title == "Second report"
    assert again["retry_count"] == 1
    assert again["human_feedback"] == feedback

    new_calls = llm.calls[calls_before:]
    planner_prompt = new_calls[0]["messages"][0].content[0].text
    analyst_prompt = new_calls[1]["messages"][0].content[0].text
    assert feedback in planner_prompt
    assert feedback in analyst_prompt


def test_low_verification_ratio_triggers_gate_automatically():
    not_enough = JudgeVerdict(verdict="not_enough_info", quote_span="", rationale="Unclear")
    orch, _ = _orchestrator([_plan(), *_data_agent_turns(), not_enough, _report()])

    paused = orch.run(_state(require_human_approval=False))

    assert paused["status"] == TaskStatus.WAITING_APPROVAL
    assert "could be verified" in paused["human_approval"].reason
    assert paused["human_approval"].risk_level == "high"


def test_verification_off_skips_judge_and_gate():
    events: List[TraceEvent] = []
    # No JudgeVerdict is scripted: a judge call would fail the test with "no scripted response".
    orch, llm = _orchestrator([_plan(), *_data_agent_turns(), _report("Unchecked")], events)

    result = orch.run(_state(verify_claims=False))

    assert result["status"] == TaskStatus.COMPLETED
    assert result["verification_result"].status == "skipped"
    assert result["final_report"].evidence_section["verification_skipped"] is True
    assert llm.responses == []
    assert any(e.event_type == "verify" and e.details.get("skipped") for e in events)


def test_resume_without_checkpoint_fails_closed():
    orch, _ = _orchestrator([])
    with pytest.raises(RuntimeError, match="No checkpoint"):
        orch.resume("never-started", {"action": "approve"})


def test_unknown_decision_is_rejected():
    supported = JudgeVerdict(verdict="supported", quote_span="48.3")
    orch, _ = _orchestrator([_plan(), *_data_agent_turns(), supported, _report()])
    orch.run(_state(require_human_approval=True))
    with pytest.raises(ValueError, match="Unknown approval action"):
        orch.resume("run-test", {"action": "maybe"})
