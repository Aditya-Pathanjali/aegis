"""LangGraph State definition for Aegis Orchestrator."""

from __future__ import annotations

from typing import Dict, List, Optional, Union

from typing_extensions import TypedDict

from aegis.models.schemas import (
    AgentExecutionResult,
    ExecutionPlan,
    FinalReport,
    HumanApprovalRequest,
    TaskStatus,
    TraceEvent,
    VerificationResult,
)


class AegisState(TypedDict, total=False):
    task_id: str
    query: str
    has_dataset: bool
    dataset_name: Optional[str]
    dataset_content: Optional[str]
    # Short description of the dataset for prompts (columns, row count); never the rows.
    dataset_summary: Optional[str]
    require_human_approval: bool
    # False skips the verifier and passes every claim to the writer (the evaluation baseline).
    verify_claims: bool
    # How many times a person asked for re-analysis at the approval step.
    retry_count: int
    # The person's feedback from the approval step, given to the planner and specialists.
    human_feedback: Optional[str]
    current_subtask_index: int
    plan: Optional[ExecutionPlan]
    specialist_results: Union[Dict[str, AgentExecutionResult], List[AgentExecutionResult]]
    verification_result: Optional[VerificationResult]
    human_approval: Optional[HumanApprovalRequest]
    final_report: Optional[FinalReport]
    trace_events: List[TraceEvent]
    status: TaskStatus
    errors: List[str]
