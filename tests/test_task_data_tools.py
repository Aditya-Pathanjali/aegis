"""Per-run data isolation, read-only SQL, query timeouts and dataset upload limits."""

from __future__ import annotations

import pandas as pd
import pytest

from aegis.config import Settings, reset_settings
from aegis.services.datasets import DatasetError, load_csv_bytes, sanitize_columns
from aegis.tools.context import TaskContext
from aegis.tools.describe_tool import DescribeDatasetTool
from aegis.tools.sql_tool import SQLQueryTool


def test_two_concurrent_tasks_see_different_datasets():
    df1 = pd.DataFrame({"sensor_id": [1, 2], "val": [10.0, 20.0]})
    df2 = pd.DataFrame({"sensor_id": [100, 200], "val": [500.0, 600.0]})

    with TaskContext(dataset=df1, task_id="task-1") as ctx1, TaskContext(dataset=df2, task_id="task-2") as ctx2:
        res1 = SQLQueryTool(context=ctx1).execute(sql="SELECT SUM(val) as total FROM dataset")
        res2 = SQLQueryTool(context=ctx2).execute(sql="SELECT SUM(val) as total FROM dataset")
        assert res1.data["rows"][0][0] == 30.0
        assert res2.data["rows"][0][0] == 1100.0

        d1 = DescribeDatasetTool(context=ctx1).execute()
        d2 = DescribeDatasetTool(context=ctx2).execute()
        assert d1.data["rows"][0]["val"] == 10.0
        assert d2.data["rows"][0]["val"] == 500.0


def test_drop_and_multi_statement_sql_rejected():
    df = pd.DataFrame({"id": [1, 2], "name": ["Alpha", "Beta"]})
    with TaskContext(dataset=df) as ctx:
        tool = SQLQueryTool(context=ctx)
        assert tool.execute(sql="SELECT * FROM dataset").data["row_count"] == 2

        drop_res = tool.execute(sql="DROP TABLE dataset")
        assert drop_res.success is False
        assert "not authorized" in drop_res.error.lower() or "denied" in drop_res.error.lower()

        assert tool.execute(sql="INSERT INTO dataset VALUES (3, 'Gamma')").success is False
        assert tool.execute(sql="DELETE FROM dataset").success is False

        multi_res = tool.execute(sql="SELECT 1; SELECT 2")
        assert multi_res.success is False
        assert "one statement at a time" in multi_res.error.lower()


def test_sql_recursive_cte_query_times_out():
    tool = SQLQueryTool(timeout_seconds=0.5)
    query = "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT count(*) FROM c"
    res = tool.execute(sql=query)
    assert res.success is False
    assert "timed out" in res.error.lower()


def test_describe_without_dataset_fails_cleanly():
    with TaskContext(dataset=None) as ctx:
        res = ctx.tools["describe_dataset"].execute()
    assert res.success is False
    assert "No dataset" in res.error


def test_upload_limits():
    reset_settings(Settings(dataset_max_bytes=100))
    with pytest.raises(DatasetError, match="limit is 100 bytes"):
        load_csv_bytes(("col1,col2\n" + "x" * 200).encode(), "big.csv")

    reset_settings(Settings(dataset_max_rows=2))
    with pytest.raises(DatasetError, match="3 rows; the limit is 2"):
        load_csv_bytes(b"id,val\n1,10\n2,20\n3,30\n", "rows.csv")

    reset_settings(Settings(dataset_max_cols=2))
    with pytest.raises(DatasetError, match="3 columns; the limit is 2"):
        load_csv_bytes(b"c1,c2,c3\n1,2,3\n", "cols.csv")

    reset_settings(Settings())
    with pytest.raises(DatasetError, match="empty"):
        load_csv_bytes(b"", "empty.csv")
    with pytest.raises(DatasetError, match="no rows"):
        load_csv_bytes(b"a,b\n", "header-only.csv")


def test_upload_sanitizes_columns_and_file_name():
    ds = load_csv_bytes(b"  First-Col! , Second@Col # ,first col\n1,2,3\n", "../../etc/data.csv")
    assert ds.columns == ["first_col", "second_col", "first_col_1"]
    assert ds.name == "data.csv"
    assert ds.row_count == 1
    assert "first_col" in ds.prompt_summary()
    assert "1,2,3" not in ds.prompt_summary()


def test_sanitize_columns_handles_leading_digits_and_blanks():
    assert sanitize_columns(["1st", "", "!!!", "ok"]) == ["c_1st", "col", "col_1", "ok"]
