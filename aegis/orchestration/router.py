"""Routing functions for the Aegis LangGraph workflow."""

from __future__ import annotations

from aegis.models.schemas import TaskStatus
from aegis.orchestration.state import AegisState


def route_next_subtask(state: AegisState) -> str:
    """Runs the next planned subtask, or moves on to verification once all are done."""
    plan = state.get("plan")
    if not plan or not plan.subtasks:
        return "verification_node"
    if state.get("current_subtask_index", 0) < len(plan.subtasks):
        return "specialist_node"
    return "verification_node"


def route_after_human_gate(state: AegisState) -> str:
    """Goes back to the planner when a person asked for re-analysis; otherwise finishes."""
    if state.get("status") == TaskStatus.RETRYING:
        return "planner_node"
    return "__end__"
