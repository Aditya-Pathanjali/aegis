"""Task-scoped data context and tool instance management."""

from __future__ import annotations

import sqlite3
import uuid
from typing import TYPE_CHECKING, Dict, Optional

import pandas as pd

if TYPE_CHECKING:
    from aegis.tools.base import BaseTool


class TaskContext:
    """
    Encapsulates isolated per-task state:
    - Parsed dataset (DataFrame)
    - Private in-memory SQLite connection loaded with table 'dataset'
    - Context-bound tool instances
    """

    def __init__(
        self,
        dataset: Optional[pd.DataFrame] = None,
        task_id: Optional[str] = None,
    ):
        self.task_id = task_id or str(uuid.uuid4())
        self.dataset: Optional[pd.DataFrame] = dataset

        # In-memory SQLite connection isolated per task
        self.sqlite_conn: sqlite3.Connection = sqlite3.connect(":memory:", check_same_thread=False)
        if self.dataset is not None:
            self.dataset.to_sql("dataset", self.sqlite_conn, if_exists="replace", index=False)

        # Bind tools to this task context
        from aegis.tools.describe_tool import DescribeDatasetTool
        from aegis.tools.rag_tool import RAGSearchTool
        from aegis.tools.sql_tool import SQLQueryTool

        self.tools: Dict[str, BaseTool] = {
            "rag_search": RAGSearchTool(),
            "describe_dataset": DescribeDatasetTool(context=self),
            "sql_query": SQLQueryTool(context=self),
        }

    @property
    def tool_registry(self):
        from aegis.tools.registry import ToolRegistry
        return ToolRegistry.from_context(self)

    def cleanup(self) -> None:
        """Closes the SQLite connection."""
        if getattr(self, "sqlite_conn", None) is not None:
            try:
                self.sqlite_conn.close()
            except Exception:
                pass

    def __enter__(self) -> TaskContext:
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.cleanup()
