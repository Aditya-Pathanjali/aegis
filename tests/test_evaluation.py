"""Grading for the evaluation: ground truth, accuracy, unsupported numbers and answer support."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aegis.agents.verification import JudgeVerdict
from aegis.config import reset_settings
from aegis.evaluation.grading import (
    Question,
    Truth,
    engines_in,
    grade_run,
    judge_answer,
    load_questions,
    score_accuracy,
    summarize,
    unsupported_numbers,
)
from aegis.models.schemas import ToolCallRecord
from tests.fakes import FakeLLM

ROOT = Path(__file__).resolve().parents[1]
TRUTH = Truth(ROOT / "data" / "samples" / "fleet_snapshot.csv", ROOT / "data" / "eval" / "fleet_snapshot_rul.csv")


def test_question_file_is_valid():
    qs = load_questions(ROOT / "data" / "eval" / "questions.json")
    assert len(qs) == 10
    assert len({q.id for q in qs}) == 10
    assert {q.type for q in qs} == {"ranking", "fact", "document"}
    for q in qs:
        if q.type == "fact":
            assert TRUTH.expected_numbers(q.truth)


def test_truth_comes_from_the_data():
    assert TRUTH.by_urgency[:3] == [20, 18, 17]
    assert TRUTH.expected_numbers({"kind": "last_cycle", "unit": 7}) == [160.0]
    assert TRUTH.expected_numbers({"kind": "latest_max", "column": "sensor_11"}) == [20.0, 48.13]
    assert TRUTH.expected_numbers({"kind": "size"}) == [20.0, 2435.0]
    assert TRUTH.expected_numbers({"kind": "mean", "unit": 3, "column": "sensor_4"})[0] == pytest.approx(1408.89, abs=0.01)


def test_engines_in_keeps_first_mention_order():
    assert engines_in("Inspect engine 20 first, then engines 18 and 17; unit 20 again.") == [20, 18, 17]
    assert engines_in("Engine units 11, 14, and 3 lead", valid={11, 3}) == [11, 3]
    assert engines_in("No engines named here, only cycle 217.") == []


def test_ranking_accuracy_against_true_rul():
    q = Question(id="rank", type="ranking", question="?", k=3)
    good = score_accuracy(q, ["Inspect engine 20, then engine 18 and engine 17."], TRUTH)
    assert good["top1_correct"] and good["hits"] == 3 and good["correct"]
    bad = score_accuracy(q, ["Engine 12 first, then engine 20 and engine 13."], TRUTH)
    assert bad["top1_correct"] is False and bad["hits"] == 1 and bad["hit_rate"] == pytest.approx(1 / 3, abs=1e-3)


def test_fact_and_document_accuracy():
    fact = Question(id="fact-size", type="fact", question="?", truth={"kind": "size"})
    assert score_accuracy(fact, ["The dataset has 20 engines and 2,435 rows."], TRUTH)["correct"]
    assert not score_accuracy(fact, ["The dataset has 20 engines and 2,400 rows."], TRUTH)["correct"]
    mean = Question(id="fact-mean", type="fact", question="?", truth={"kind": "mean", "unit": 3, "column": "sensor_4"})
    assert score_accuracy(mean, ["Engine 3 averages 1408.89."], TRUTH)["correct"]
    assert not score_accuracy(mean, ["Engine 3 averages 1400."], TRUTH)["correct"]
    doc = Question(id="doc", type="document", question="?", truth={"kind": "terms", "all": ["ps30", "psia"]})
    assert score_accuracy(doc, ["sensor_11 is Ps30, static pressure in psia."], TRUTH)["correct"]
    assert score_accuracy(doc, ["sensor_11 is Ps30."], TRUTH)["missing_terms"] == ["psia"]


def _records():
    return [
        ToolCallRecord(call_id="c1", tool_name="sql_query", arguments={"sql": "SELECT unit_number, MAX(sensor_11) FROM dataset"},
                       output={"columns": ["unit_number", "s11"], "rows": [[20, 48.13], [3, 47.88]]}, success=True),
    ]


def test_unsupported_numbers_are_counted_without_a_model():
    out = unsupported_numbers(["Engine 20 reads 48.13.", "Engine 3 reads 47.88 and engine 9 reads 51.2."], _records())
    assert out["stated"] == 6  # 20, 48.13, 3, 47.88, 9, 51.2
    assert out["unsupported"] == 2  # 9 and 51.2 appear nowhere in the evidence
    assert out["unsupported_values"] == [9.0, 51.2]


def test_judge_answer_uses_the_verifier():
    llm = FakeLLM(responses=[
        JudgeVerdict(verdict="supported", quote_span="[20, 48.13]"),
        JudgeVerdict(verdict="not_enough_info"),
    ])
    out = judge_answer(["Engine 20 reads 48.13.", "Engine 20 should be inspected first."], _records(), llm)
    assert out["statements"] == 2 and out["supported"] == 1
    assert [v["status"] for v in out["verdicts"]] == ["supported", "unsupported"]


def _detail(final: str, verify: bool = True):
    return {
        "id": "run-0123456789ab",
        "status": "completed",
        "verify_claims": verify,
        "report": {"executive_summary": {"final_finding": final, "actionable_recommendations": [], "key_conclusions": []}},
        "verification": {"status": "passed" if verify else "skipped", "claims": [{"status": "supported"}, {"status": "unsupported"}]},
        "findings": [{}, {}],
        "evidence": {"c1": {"call_id": "c1", "tool_name": "sql_query", "arguments": _records()[0].arguments,
                            "output": _records()[0].output, "success": True}},
        "totals": {"duration_s": 30.0, "total_tokens": 1000, "llm_calls": 5, "cost_usd": 0.0},
    }


def test_grade_and_summarize_two_modes():
    q = Question(id="fact-latest-ps30", type="fact", question="?", truth={"kind": "latest_max", "column": "sensor_11"})
    on = grade_run(q, _detail("Engine 20 has the highest latest reading, 48.13."), TRUTH,
                   FakeLLM(responses=[JudgeVerdict(verdict="supported", quote_span="[20, 48.13]")]))
    off = grade_run(q, _detail("Engine 20 has the highest latest reading, 49.5.", verify=False), TRUTH,
                    FakeLLM(responses=[JudgeVerdict(verdict="not_enough_info")]))
    assert on["accuracy"]["correct"] and not off["accuracy"]["correct"]
    assert on["claims_kept"] == 1 and off["claims_kept"] is None
    s_on, s_off = summarize([on]), summarize([off])
    assert s_on["answer_support_rate"] == 1.0 and s_off["answer_support_rate"] == 0.0
    assert s_on["unsupported_number_rate"] == 0.0 and s_off["unsupported_number_rate"] == 0.5
    assert s_on["facts_correct"] == 1 and s_off["facts_correct"] == 0
    failed = summarize([on, {"question_id": "x", "status": "failed", "answer": []}])
    assert failed["failed"] == 1 and failed["answered"] == 1


def test_evaluation_endpoint(tmp_path, monkeypatch):
    from aegis.api.main import app

    path = tmp_path / "results.json"
    monkeypatch.setenv("AEGIS_EVAL_RESULTS", str(path))
    reset_settings(None)
    with TestClient(app) as client:
        resp = client.get("/api/evaluation")
        assert resp.status_code == 404
        assert "Not measured yet" in resp.json()["detail"]

        path.write_text(json.dumps({
            "generated_at": "2026-11-28T00:00:00+00:00", "provider": "gemini", "model": "m", "method": "x",
            "questions": [{"id": "q", "type": "fact", "question": "?"}],
            "modes": {"on": summarize([]), "off": summarize([])}, "rows": [],
        }), encoding="utf-8")
        data = client.get("/api/evaluation").json()
        assert data["model"] == "m" and data["modes"]["on"]["runs"] == 0
