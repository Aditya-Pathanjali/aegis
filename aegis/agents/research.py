"""Research Agent for literature, RAG retrieval, and empirical evidence gathering."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from aegis.agents.base import BaseAgent
from aegis.agents.tool_agent import run_tool_agent
from aegis.models.schemas import AgentExecutionResult, AgentRole, SubTask, ToolCallRecord


class ResearchAgent(BaseAgent):
    """Retrieves and synthesizes empirical technical evidence from RAG knowledge bases."""

    SYSTEM_PROMPT = (
        "You are the Aegis Research Specialist Agent.\n"
        "Rules:\n"
        "1. Cite retrieved chunks: Query the RAG knowledge base using rag_search to find relevant standards, manuals, and papers.\n"
        "2. Formulate atomic, verifiable claims: Exactly one clear, atomic, verifiable technical claim per finding.\n"
        "3. Acknowledge when no info found: If the retrieved documents do not contain sufficient evidence, state this clearly in limitations.\n"
        "4. Every finding must cite valid evidence references (chunk IDs or tool_call IDs) produced directly during this execution run."
    )

    def __init__(self, llm_provider=None, tool_registry=None):
        super().__init__(role=AgentRole.RESEARCH, llm_provider=llm_provider, tool_registry=tool_registry)

    def execute(
        self,
        subtask: SubTask,
        context: Optional[Dict[str, Any]] = None,
        on_tool_call: Optional[Callable[[ToolCallRecord], None]] = None,
    ) -> AgentExecutionResult:
        user_prompt = (
            f"Research Subtask: {subtask.description or subtask.title}\n"
        )
        if context and "upstream_context" in context and context["upstream_context"]:
            user_prompt += f"\nUpstream Results:\n{context['upstream_context']}\n"
        if context and "content" in context and context["content"]:
            user_prompt += f"\nDataset:\n{context['content']}\n"
        if context and context.get("feedback"):
            user_prompt += f"\nReviewer feedback on the previous report (address it):\n{context['feedback']}\n"

        # Permissions: only tools in subtask.tools, restricted to rag_search
        # Every tool the role allows, not only the ones the plan listed: a plan that names
        # describe_dataset alone must not stop the analyst from running the SQL it needs.
        permitted_tools = ["rag_search"]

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
