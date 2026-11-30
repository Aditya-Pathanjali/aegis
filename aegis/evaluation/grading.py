"""Grades one finished run against ground truth computed from the data.

Three measurements, identical for every run whether or not its verifier was on:

* Answer support: every statement of the final answer (finding, actions, conclusions) goes
  through the VerificationAgent against everything the run gathered. A statement counts as
  supported only if the judge quotes the evidence word for word and its numbers match.
* Unsupported numbers: numbers stated in the answer that appear nowhere in that evidence.
  Deterministic; no model involved.
* Accuracy: ranking questions are scored against NASA's true remaining useful life, fact
  questions against values computed from the CSV, document questions by required terms.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from aegis.agents.verification import VerificationAgent, extract_numbers, number_in_evidence
from aegis.llm.base import LLMProvider
from aegis.models.schemas import (
    AgentExecutionResult,
    AgentRole,
    EvidenceRef,
    Finding,
    ToolCallRecord,
)

ENGINE_LIST = re.compile(
    r"\b(?:engine|unit)s?(?:\s+units?)?(?:\s+no\.)?\s+"
    r"(\d+(?:(?:\s*,\s*(?:and\s+)?|\s+and\s+|\s*&\s*)(?:(?:engine|unit)s?\s+)?\d+)*)",
    re.IGNORECASE,
)


@dataclass
class Question:
    id: str
    type: str  # ranking | fact | document
    question: str
    k: int = 3
    truth: Dict[str, Any] = field(default_factory=dict)


def load_questions(path: Path) -> List[Question]:
    return [Question(**q) for q in json.loads(path.read_text(encoding="utf-8"))]


def engines_in(text: str, valid: Optional[set] = None) -> List[int]:
    """Engine numbers in the order a text first names them ("engine units 11, 14, and 3")."""
    found: List[int] = []
    for m in ENGINE_LIST.finditer(text):
        for n in re.findall(r"\d+", m.group(1)):
            v = int(n)
            if (valid is None or v in valid) and v not in found:
                found.append(v)
    return found


class Truth:
    """Answers computed from the dataset and NASA's remaining-useful-life file."""

    def __init__(self, fleet_csv: Path, rul_csv: Path):
        self.df = pd.read_csv(fleet_csv)
        rul = pd.read_csv(rul_csv)
        self.by_urgency: List[int] = [int(u) for u in rul.sort_values(["true_rul", "unit_number"])["unit_number"]]
        self.true_rul: Dict[int, int] = {int(r.unit_number): int(r.true_rul) for r in rul.itertuples()}
        self.units = set(int(u) for u in self.df["unit_number"].unique())

    def expected_numbers(self, truth: Dict[str, Any]) -> List[float]:
        df = self.df
        kind = truth["kind"]
        if kind == "last_cycle":
            return [float(df[df.unit_number == truth["unit"]].time_cycles.max())]
        if kind == "latest_max":
            last = df.loc[df.groupby("unit_number").time_cycles.idxmax()]
            top = last.sort_values(truth["column"], ascending=False).iloc[0]
            return [float(top.unit_number), float(top[truth["column"]])]
        if kind == "mean":
            return [float(df[df.unit_number == truth["unit"]][truth["column"]].mean())]
        if kind == "size":
            return [float(df.unit_number.nunique()), float(len(df))]
        raise ValueError(f"Unknown truth kind: {kind}")


def close_enough(value: float, expected: float) -> bool:
    """Equal at the precision people write numbers: 0.05% relative, or 0.01 absolute."""
    return abs(value - expected) <= max(0.01, abs(expected) * 0.0005)


# ----- reading a run ------------------------------------------------------------------------


def answer_statements(detail: Dict[str, Any]) -> List[str]:
    report = detail.get("report") or {}
    s = report.get("executive_summary") or {}
    out = [s.get("final_finding") or ""]
    out += list(s.get("actionable_recommendations") or [])
    out += list(s.get("key_conclusions") or [])
    return [t.strip() for t in out if t and t.strip()]


def evidence_records(detail: Dict[str, Any]) -> List[ToolCallRecord]:
    records = []
    for e in (detail.get("evidence") or {}).values():
        records.append(
            ToolCallRecord(
                call_id=e["call_id"],
                tool_name=e["tool_name"],
                arguments=e.get("arguments") or {},
                output=e.get("output"),
                success=bool(e.get("success", True)),
                error=e.get("error"),
            )
        )
    return [r for r in records if r.success and r.output is not None]


def evidence_numbers(records: List[ToolCallRecord]) -> List[float]:
    nums: List[float] = []
    for r in records:
        text = json.dumps(r.arguments) + "\n" + (json.dumps(r.output) if not isinstance(r.output, str) else r.output)
        nums.extend(extract_numbers(text, include_identifier_indices=True))
    return nums


def unsupported_numbers(statements: List[str], records: List[ToolCallRecord]) -> Dict[str, Any]:
    """Numbers stated in the answer that appear nowhere in what the run gathered."""
    pool = evidence_numbers(records)
    stated: List[float] = []
    missing: List[float] = []
    for s in statements:
        for n in extract_numbers(s):
            stated.append(n)
            if not number_in_evidence(n, pool):
                missing.append(n)
    return {"stated": len(stated), "unsupported": len(missing), "unsupported_values": missing[:20]}


def judge_answer(statements: List[str], records: List[ToolCallRecord], llm: LLMProvider) -> Dict[str, Any]:
    """Runs the verifier over the answer's own statements, each citing all the run's evidence."""
    if not statements:
        return {"statements": 0, "supported": 0, "verdicts": []}
    refs = [EvidenceRef(kind="tool_call", ref_id=r.call_id) for r in records if r.call_id]
    findings = [Finding(statement=s, evidence=list(refs)) for s in statements]
    result = AgentExecutionResult(
        subtask_id="answer", agent_role=AgentRole.SYNTHESIZER, output_summary="final answer",
        findings=findings, tool_calls=records,
    )
    v = VerificationAgent(llm_provider=llm).execute(specialist_results=[result], original_query="")
    verdicts = [{"statement": c.claim, "status": c.status, "numeric_mismatch": c.numeric_mismatch} for c in v.claims]
    return {
        "statements": len(verdicts),
        "supported": sum(1 for c in v.claims if c.status == "supported"),
        "verdicts": verdicts,
        "judge_calls": (v.metadata or {}).get("call_count", 0),
        "judge_cost_usd": (v.metadata or {}).get("cost_usd"),
    }


def score_accuracy(q: Question, statements: List[str], truth: Truth) -> Dict[str, Any]:
    text = " ".join(statements)
    if q.type == "ranking":
        named = engines_in(text, truth.units)
        target = truth.by_urgency[: q.k]
        hits = len(set(named[: q.k]) & set(target))
        return {
            "named": named[:10],
            "expected": target,
            "top1_correct": bool(named) and named[0] == truth.by_urgency[0],
            "hits": hits,
            "hit_rate": round(hits / q.k, 4),
            "correct": hits == q.k,
        }
    if q.type == "fact":
        expected = truth.expected_numbers(q.truth)
        stated = extract_numbers(text)
        found = [any(close_enough(s, e) for s in stated) for e in expected]
        return {"expected": expected, "found": found, "correct": all(found)}
    if q.type == "document":
        low = text.lower()
        need_all = [t for t in q.truth.get("all", []) if t not in low]
        any_terms = q.truth.get("any", [])
        ok = not need_all and (not any_terms or any(t in low for t in any_terms))
        return {"missing_terms": need_all, "correct": ok}
    raise ValueError(f"Unknown question type: {q.type}")


def grade_run(q: Question, detail: Dict[str, Any], truth: Truth, judge_llm: Optional[LLMProvider]) -> Dict[str, Any]:
    statements = answer_statements(detail)
    records = evidence_records(detail)
    verification = detail.get("verification") or {}
    claims = verification.get("claims") or []
    return {
        "question_id": q.id,
        "run_id": detail.get("id"),
        "status": detail.get("status"),
        "verify_claims": detail.get("verify_claims"),
        "answer": statements,
        "claims_made": len(claims) if verification.get("status") != "skipped" else len(detail.get("findings") or []),
        "claims_kept": sum(1 for c in claims if c.get("status") == "supported") if verification.get("status") != "skipped" else None,
        "numbers": unsupported_numbers(statements, records),
        "support": judge_answer(statements, records, judge_llm) if judge_llm is not None else None,
        "accuracy": score_accuracy(q, statements, truth),
        "totals": detail.get("totals"),
    }


def summarize(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregates graded runs of one mode. Failed runs are counted, not scored."""
    done = [r for r in rows if r.get("status") in ("completed", "waiting_approval") and r.get("answer")]
    statements = sum((r["support"] or {}).get("statements", 0) for r in done)
    supported = sum((r["support"] or {}).get("supported", 0) for r in done)
    nums = sum(r["numbers"]["stated"] for r in done)
    bad_nums = sum(r["numbers"]["unsupported"] for r in done)
    ranking = [r for r in done if r["accuracy"].get("hit_rate") is not None]
    facts = [r for r in done if r["question_id"].startswith("fact-")]
    docs = [r for r in done if r["question_id"].startswith("doc-")]
    totals = [r.get("totals") or {} for r in done]
    costs = [t.get("cost_usd") for t in totals]
    return {
        "runs": len(rows),
        "answered": len(done),
        "failed": len(rows) - len(done),
        "answer_statements": statements,
        "answer_statements_supported": supported,
        "answer_support_rate": round(supported / statements, 4) if statements else None,
        "numbers_stated": nums,
        "numbers_unsupported": bad_nums,
        "unsupported_number_rate": round(bad_nums / nums, 4) if nums else None,
        "ranking_questions": len(ranking),
        "ranking_top1_correct": sum(1 for r in ranking if r["accuracy"]["top1_correct"]),
        "ranking_mean_hit_rate": round(sum(r["accuracy"]["hit_rate"] for r in ranking) / len(ranking), 4) if ranking else None,
        "fact_questions": len(facts),
        "facts_correct": sum(1 for r in facts if r["accuracy"]["correct"]),
        "document_questions": len(docs),
        "documents_correct": sum(1 for r in docs if r["accuracy"]["correct"]),
        "claims_made": sum(r["claims_made"] or 0 for r in done),
        "claims_kept": sum(r["claims_kept"] or 0 for r in done) if all(r["claims_kept"] is not None for r in done) else None,
        "mean_duration_s": round(sum(t.get("duration_s", 0) for t in totals) / len(totals), 1) if totals else None,
        "total_tokens": sum(t.get("total_tokens", 0) for t in totals),
        "total_llm_calls": sum(t.get("llm_calls", 0) for t in totals),
        "total_cost_usd": None if any(c is None for c in costs) else round(sum(costs), 6),
    }
