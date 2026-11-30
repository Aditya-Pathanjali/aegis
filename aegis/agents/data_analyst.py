"""Data Analyst Agent: answers questions about the dataset with read-only SQL."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from aegis.agents.base import BaseAgent
from aegis.agents.tool_agent import run_tool_agent
from aegis.models.schemas import AgentExecutionResult, AgentRole, SubTask, ToolCallRecord


class DataAnalystAgent(BaseAgent):
    """Performs empirical statistical analysis and modeling on uploaded task datasets."""

    SYSTEM_PROMPT = (
        "You are the Aegis Data Analyst Specialist Agent.\n"
        "Rules:\n"
        "1. Use the tools: inspect columns and stats with describe_dataset, and compute answers with read-only SQL on the `dataset` table using sql_query. Aggregate in SQL (GROUP BY, AVG, MIN/MAX, window functions) instead of selecting raw rows.\n"
        "2. Quote exact values: Formulate clear, atomic claims quoting the exact numeric and statistical values obtained from tool execution.\n"
        "3. Document dataset limitations: Explicitly document any data quality issues, missing values, or questions that could not be answered from the dataset in limitations.\n"
        "4. Every finding must cite valid tool_call evidence references produced directly during this execution run."
    )

    def __init__(self, llm_provider=None, tool_registry=None):
        super().__init__(role=AgentRole.DATA_ANALYST, llm_provider=llm_provider, tool_registry=tool_registry)

    def execute(
        self,
        subtask: SubTask,
        context: Optional[Dict[str, Any]] = None,
        on_tool_call: Optional[Callable[[ToolCallRecord], None]] = None,
    ) -> AgentExecutionResult:
        user_prompt = (
            f"Data Analysis Subtask: {subtask.description or subtask.title}\n"
        )
        if context and "upstream_context" in context and context["upstream_context"]:
            user_prompt += f"\nUpstream Results:\n{context['upstream_context']}\n"
        if context and "content" in context and context["content"]:
            user_prompt += f"\nDataset:\n{context['content']}\n"
        if context and context.get("feedback"):
            user_prompt += f"\nReviewer feedback on the previous report (address it):\n{context['feedback']}\n"

        # Permissions: only tools in subtask.tools, restricted to allowed analyst tools
        # Every tool the role allows, not only the ones the plan listed: a plan that names
        # describe_dataset alone must not stop the analyst from running the SQL it needs.
        permitted_tools = ["describe_dataset", "sql_query"]

        return run_tool_agent(
            llm_provider=self.llm,
            system_prompt=self.SYSTEM_PROMPT,
            user_prompt=user_prompt,
            permitted_tool_names=permitted_tools,
            tool_registry=self.tool_registry,
            role=self.role,
            subtask_id=subtask.id,
            on_tool_call=on_tool_call,
        )
