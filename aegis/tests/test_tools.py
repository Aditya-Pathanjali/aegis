"""Unit tests for the data tools and the tool registry's role permissions."""

import pandas as pd

from aegis.config import Settings, reset_settings
from aegis.models.schemas import AgentRole
from aegis.tools.context import TaskContext
from aegis.tools.registry import ToolRegistry
from aegis.tools.sql_tool import SQLQueryTool


def test_sql_query_tool():
    df = pd.DataFrame({"status_flag": ["OK", "WARN"], "metric_val": [10.0, 20.0]})
    with TaskContext(dataset=df) as ctx:
        tool = SQLQueryTool(context=ctx)
        res = tool.execute(sql="SELECT status_flag, AVG(metric_val) FROM dataset GROUP BY status_flag;")
    assert res.success is True
    assert res.data["row_count"] == 2
    assert res.data["truncated"] is False
    assert "status_flag" in res.data["columns"]


def test_sql_query_tool_is_read_only():
    df = pd.DataFrame({"a": [1, 2]})
    with TaskContext(dataset=df) as ctx:
        tool = ctx.tools["sql_query"]
        for statement in ("DELETE FROM dataset", "DROP TABLE dataset", "INSERT INTO dataset VALUES (3)"):
            res = tool.execute(sql=statement)
            assert res.success is False, statement
        assert tool.execute(sql="SELECT COUNT(*) FROM dataset").data["rows"] == [[2]]


def test_sql_query_output_is_capped_to_tool_output_limit():
    reset_settings(Settings(tool_output_limit=1000))
    df = pd.DataFrame({"unit": range(2000), "value": [1.23456789] * 2000})
    with TaskContext(dataset=df) as ctx:
        res = ctx.tools["sql_query"].execute(sql="SELECT * FROM dataset")
    assert res.success is True
    assert res.data["truncated"] is True
    assert 0 < res.data["row_count"] < 2000
    assert res.data["row_count"] == len(res.data["rows"])
    import json

    assert len(json.dumps(res.data)) <= 1000


def test_describe_dataset_tool():
    df = pd.DataFrame({"unit_number": [1, 1, 2], "sensor_2": [641.8, 642.1, 643.0]})
    with TaskContext(dataset=df) as ctx:
        res = ctx.tools["describe_dataset"].execute()
    assert res.success is True
    assert res.data["columns"] == ["unit_number", "sensor_2"]
    assert res.data["numeric_stats"]["sensor_2"]["max"] == 643.0


def test_tool_registry_permissions():
    reg = ToolRegistry()

    # The planner may not run tools at all.
    rec1 = reg.execute_tool(AgentRole.PLANNER, "sql_query", {"sql": "SELECT 1"})
    assert rec1.success is False
    assert "Security Policy Violation" in rec1.error

    # Researchers search documents but cannot query the dataset.
    rec2 = reg.execute_tool(AgentRole.RESEARCH, "sql_query", {"sql": "SELECT 1"})
    assert rec2.success is False

    # The data analyst may run SQL.
    rec3 = reg.execute_tool(AgentRole.DATA_ANALYST, "sql_query", {"sql": "SELECT 42 AS answer"})
    assert rec3.success is True
    assert rec3.output["rows"] == [[42]]

    # The Python sandbox was removed; its name is not a registered tool any more.
    assert reg.get_tool("python_exec") is None
    rec4 = reg.execute_tool(AgentRole.DATA_ANALYST, "python_exec", {"code": "x = 1"})
    assert rec4.success is False
    assert sorted(reg.list_available_tools(AgentRole.DATA_ANALYST)) == ["describe_dataset", "sql_query"]
