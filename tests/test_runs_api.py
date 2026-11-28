"""End-to-end tests of the in-process run manager through the HTTP API, with a scripted LLM."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Callable, List

import pytest
from fastapi.testclient import TestClient

from aegis.agents.verification import JudgeVerdict
from aegis.api.main import app
from aegis.config import get_settings, reset_settings
from aegis.models.llm_outputs import AgentRole as PlanRole
from aegis.models.llm_outputs import PlannedSubtask, PlanOutput
from aegis.models.schemas import (
    EvidenceRef,
    Finding,
    SpecialistOutput,
    SynthesizerOutput,
    TaskStatus,
)
from aegis.services.runs import RunCancelled, RunManager, RunTimedOut, _GuardedLLM, set_run_manager
from tests.fakes import FakeLLM, fake_text, fake_tool_call

FLEET_CSV = "unit_number,time_cycles,sensor_11\n1,1,47.2\n1,2,47.5\n2,1,47.9\n2,2,48.3\n"


def _script(call_id: str = "call-sql-1", verdict: str = "supported", title: str = "Inspection priority") -> List[Any]:
    return [
        PlanOutput(
            objective="Rank engines",
            subtasks=[PlannedSubtask(id="st-1", description="Find the highest sensor_11", role=PlanRole.DATA_ANALYST, tools=["sql_query"])],
        ),
        fake_tool_call(
            name="sql_query",
            args={"sql": "SELECT unit_number, MAX(sensor_11) AS s11 FROM dataset GROUP BY unit_number ORDER BY s11 DESC"},
            tool_call_id=call_id,
        ),
        fake_text("Engine 2."),
        SpecialistOutput(
            summary="Engine 2 is highest.",
            findings=[Finding(statement="Engine 2 has the highest sensor_11 reading of 48.3.", evidence=[EvidenceRef(kind="tool_call", ref_id=call_id)])],
        ),
        JudgeVerdict(verdict=verdict, quote_span="48.3" if verdict == "supported" else ""),
        SynthesizerOutput(title=title, final_finding="Inspect engine 2 first.", actionable_recommendations=["Inspect engine 2."]),
    ]


@pytest.fixture()
def sample_csv(tmp_path, monkeypatch) -> Path:
    path = tmp_path / "fleet.csv"
    path.write_text(FLEET_CSV, encoding="utf-8")
    monkeypatch.setenv("AEGIS_SAMPLE_DATASET", str(path))
    reset_settings(None)
    return path


@pytest.fixture()
def client_with(monkeypatch, sample_csv) -> Callable[[List[Any]], TestClient]:
    """Builds a TestClient whose runs use a FakeLLM scripted with `responses`."""
    monkeypatch.setattr("aegis.api.routes._llm_problem", lambda: None)
    clients: List[TestClient] = []

    def make(responses: List[Any]) -> TestClient:
        llm = FakeLLM(responses=responses)
        set_run_manager(RunManager(settings=get_settings(), llm_factory=lambda: llm))
        client = TestClient(app)
        client.__enter__()
        clients.append(client)
        return client

    yield make
    for c in clients:
        c.__exit__(None, None, None)


def _wait(client: TestClient, run_id: str, statuses: set[str], timeout: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        data = client.get(f"/api/runs/{run_id}").json()
        if data["status"] in statuses:
            return data
        time.sleep(0.02)
    raise AssertionError(f"run {run_id} never reached {statuses}; last status {data['status']}")


def test_full_run_returns_report_evidence_and_totals(client_with):
    client = client_with(_script())
    created = client.post("/api/runs", json={"query": "Which engine should we inspect first?"})
    assert created.status_code == 202
    run_id = created.json()["id"]
    assert created.json()["status"] in ("queued", "planning", "executing")

    run = _wait(client, run_id, {"completed"})

    assert run["report"]["title"] == "Inspection priority"
    assert run["report"]["agent_execution_trace"] == []  # the trace is sent once, in "events"
    assert run["dataset"]["name"] == "fleet.csv" and run["dataset"]["is_sample"] is True
    claim = run["verification"]["claims"][0]
    assert claim["status"] == "supported"
    assert claim["evidence_sources"] == ["call-sql-1"]
    evidence = run["evidence"]["call-sql-1"]
    assert evidence["tool_name"] == "sql_query"
    assert evidence["output"]["rows"][0] == [2, 48.3]
    assert run["claims_checked"] == 1 and run["claims_supported"] == 1
    assert run["totals"]["llm_calls"] == 6
    assert run["totals"]["duration_s"] >= 0
    types = [e["event_type"] for e in run["events"]]
    assert types[0] == "run_start" and types[-1] == "complete"
    assert "tool_call" in types

    # Saved to disk and listed.
    saved = json.loads((get_settings().runs_dir / f"{run_id}.json").read_text(encoding="utf-8"))
    assert saved["status"] == "completed"
    assert [r["id"] for r in client.get("/api/runs").json()] == [run_id]


def test_event_stream_replays_history_and_ends(client_with):
    client = client_with(_script())
    run_id = client.post("/api/runs", json={"query": "Which engine first?"}).json()["id"]
    _wait(client, run_id, {"completed"})

    with client.stream("GET", f"/api/runs/{run_id}/events") as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        body = "".join(resp.iter_text())
    blocks = [b for b in body.split("\n\n") if b.strip()]
    kinds = [b.splitlines()[0].removeprefix("event: ") for b in blocks]
    assert kinds[-1] == "end"
    assert kinds[-2] == "status"
    assert kinds.count("trace") >= 5
    status = json.loads(blocks[-2].splitlines()[1].removeprefix("data: "))
    assert status["status"] == "completed"


def test_approval_flow_and_conflicts(client_with):
    client = client_with(_script())
    run_id = client.post("/api/runs", json={"query": "Which engine first?", "require_approval": True}).json()["id"]

    waiting = _wait(client, run_id, {"waiting_approval"})
    assert waiting["approval"]["status"] == "pending"
    assert waiting["report"]["title"] == "Inspection priority"

    resp = client.post(f"/api/runs/{run_id}/decision", json={"action": "approve", "feedback": "  Good.  "})
    assert resp.status_code == 202
    done = _wait(client, run_id, {"completed"})
    assert done["approval"]["status"] == "approved"
    assert done["approval"]["feedback"] == "Good."

    again = client.post(f"/api/runs/{run_id}/decision", json={"action": "approve"})
    assert again.status_code == 409
    assert client.post(f"/api/runs/{run_id}/cancel").status_code == 409


def test_reanalysis_runs_again_with_feedback(client_with):
    client = client_with(_script() + _script(call_id="call-sql-2", title="Second report"))
    run_id = client.post("/api/runs", json={"query": "Which engine first?", "require_approval": True}).json()["id"]
    _wait(client, run_id, {"waiting_approval"})

    client.post(f"/api/runs/{run_id}/decision", json={"action": "request_reanalysis", "feedback": "Compare to the fleet."})
    second = _wait(client, run_id, {"waiting_approval"})
    deadline = time.monotonic() + 5
    while second["report"]["title"] != "Second report" and time.monotonic() < deadline:
        time.sleep(0.02)
        second = client.get(f"/api/runs/{run_id}").json()
    assert second["report"]["title"] == "Second report"
    assert second["retry_count"] == 1
    assert "call-sql-2" in second["evidence"] and "call-sql-1" not in second["evidence"]


def test_cancel_while_waiting(client_with):
    client = client_with(_script())
    run_id = client.post("/api/runs", json={"query": "Which engine first?", "require_approval": True}).json()["id"]
    _wait(client, run_id, {"waiting_approval"})

    assert client.post(f"/api/runs/{run_id}/cancel").status_code == 202
    run = _wait(client, run_id, {"cancelled"})
    assert run["events"][-1]["event_type"] == "cancelled"


def test_cancel_while_running_stops_before_next_llm_call(monkeypatch, sample_csv):
    monkeypatch.setattr("aegis.api.routes._llm_problem", lambda: None)
    started, release = threading.Event(), threading.Event()
    script = _script()

    class SlowPlanner(FakeLLM):
        def structured(self, *args: Any, **kwargs: Any):
            if not started.is_set():
                started.set()
                release.wait(5)
            return super().structured(*args, **kwargs)

    llm = SlowPlanner(responses=script)
    set_run_manager(RunManager(settings=get_settings(), llm_factory=lambda: llm))
    with TestClient(app) as client:
        run_id = client.post("/api/runs", json={"query": "Which engine first?"}).json()["id"]
        assert started.wait(5)
        assert client.post(f"/api/runs/{run_id}/cancel").status_code == 202
        release.set()
        run = _wait(client, run_id, {"cancelled"})
    # Only the planner call happened; the analyst never called the model.
    assert len(llm.calls) == 1
    assert run["error"] is None


def test_uploaded_csv_is_used_instead_of_sample(client_with):
    client = client_with(_script())
    upload = "unit_number,time_cycles,sensor_11\n1,1,10.0\n2,1,48.3\n"
    resp = client.post(
        "/api/runs",
        data={"query": "Which engine first?", "verify_claims": "true"},
        files={"file": ("my fleet.csv", upload.encode(), "text/csv")},
    )
    assert resp.status_code == 202, resp.text
    run = _wait(client, resp.json()["id"], {"completed", "waiting_approval"})
    assert run["dataset"]["name"] == "my fleet.csv"
    assert run["dataset"]["is_sample"] is False
    assert run["dataset"]["row_count"] == 2


def test_bad_requests(client_with):
    client = client_with([])
    assert client.post("/api/runs", json={"query": "hi"}).status_code == 422
    assert client.post("/api/runs", json={"query": "x" * 2001}).status_code == 422
    assert client.post("/api/runs", content=b"not json", headers={"content-type": "application/json"}).status_code == 400
    bad_csv = client.post("/api/runs", data={"query": "Which engine?"}, files={"file": ("e.csv", b"", "text/csv")})
    assert bad_csv.status_code == 422
    assert client.get("/api/runs/..%2F..%2Fetc").status_code == 404
    assert client.get("/api/runs/run-1;rm").status_code == 404
    assert client.get("/api/runs/run-000000000000").status_code == 404
    assert client.post("/api/runs/run-000000000000/decision", json={"action": "approve"}).status_code == 404
    assert client.post("/api/runs/run-000000000000/decision", json={"action": "maybe"}).status_code == 422


def test_health_dataset_and_documents(client_with):
    client = client_with([])
    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["sample_dataset"] == "fleet.csv"
    ds = client.get("/api/dataset").json()
    assert ds["row_count"] == 4
    assert ds["units"] == [
        {"unit_number": 1, "rows": 2, "last_cycle": 2},
        {"unit_number": 2, "rows": 2, "last_cycle": 2},
    ]
    assert client.get("/api/documents").json() == []


def test_history_survives_restart_and_unfinished_runs_become_failed(client_with):
    client = client_with(_script())
    run_id = client.post("/api/runs", json={"query": "Which engine first?", "require_approval": True}).json()["id"]
    _wait(client, run_id, {"waiting_approval"})

    # A new manager over the same folder simulates a server restart.
    restarted = RunManager(settings=get_settings())
    stored = restarted.get(run_id)
    assert stored.status == TaskStatus.FAILED
    assert "stopped before this run finished" in stored.detail()["error"]
    assert restarted.list()[0]["id"] == run_id
    restarted.shutdown()


def test_guard_stops_calls_after_cancel_or_deadline():
    inner = FakeLLM(responses=["unused"])
    cancel = threading.Event()
    guarded = _GuardedLLM(inner, cancel, time.monotonic() + 60, 60)
    cancel.set()
    with pytest.raises(RunCancelled):
        guarded.chat(messages=[])
    late = _GuardedLLM(inner, threading.Event(), time.monotonic() - 1, 30)
    with pytest.raises(RunTimedOut, match="30-second limit"):
        late.structured(messages=[], schema=SpecialistOutput)
    assert inner.calls == []
    assert guarded.model == "fake-model"  # other attributes pass through


def test_dataset_series_and_varying_columns(client_with):
    client = client_with([])
    ds = client.get("/api/dataset").json()
    assert ds["varying_columns"] == ["sensor_11"]
    series = client.get("/api/dataset/series", params={"column": "sensor_11", "points": 5}).json()
    assert series["column"] == "sensor_11"
    by_unit = {u["unit_number"]: u for u in series["units"]}
    assert by_unit[2]["last_cycle"] == 2 and by_unit[2]["latest"] == 48.3
    assert by_unit[2]["trend"] == pytest.approx(0.4)  # 48.3 - 47.9
    assert [p[0] for p in by_unit[1]["points"]] == [1, 2]
    assert client.get("/api/dataset/series", params={"column": "nope"}).status_code == 422
