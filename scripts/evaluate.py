"""Runs the evaluation: every question with the verifier on and off, graded the same way.

    uv run python scripts/evaluate.py                 # run what is missing, then summarise
    uv run python scripts/evaluate.py --only fact-size --modes on
    uv run python scripts/evaluate.py --summarize     # rebuild results.json from saved runs

Each graded run is saved to data/eval/runs/<question>.<mode>.json as soon as it finishes, so
an interrupted evaluation (for example, a free-tier quota running out) continues where it
stopped. The runs themselves are also saved in runs/ and can be opened in the web app.
The summary goes to data/eval/results.json, which the app's Results page shows.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
EVAL = ROOT / "data" / "eval"
RUNS = EVAL / "runs"
MODES = {"on": True, "off": False}
FINISHED = {"completed", "waiting_approval", "failed", "cancelled", "rejected"}

METHOD = (
    "Each question runs twice on the 20-engine fleet: with the verifier on, and with it off "
    "(claims go to the writer unchecked). Both answers are then graded the same way. Answer "
    "support: each statement of the final answer goes through the verifier against everything "
    "that run gathered; it counts as supported only if the judge quotes the evidence word for "
    "word and its numbers match. Unsupported numbers: numbers in the answer that appear nowhere "
    "in that evidence, counted without a model. Accuracy: ranking questions against NASA's true "
    "remaining useful life, fact questions against values computed from the CSV, document "
    "questions by required terms. The judge is the same model that answers."
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--modes", default="on,off", help="Comma-separated: on, off (default both).")
    parser.add_argument("--only", default="", help="Comma-separated question ids to run.")
    parser.add_argument("--summarize", action="store_true", help="Only rebuild results.json from saved runs.")
    parser.add_argument("--rerun", action="store_true", help="Run again even if a saved result exists.")
    args = parser.parse_args()

    load_dotenv(ROOT / ".env", override=False)

    from aegis.config import get_settings
    from aegis.evaluation.grading import Truth, load_questions, summarize

    settings = get_settings()
    questions = load_questions(EVAL / "questions.json")
    if args.only:
        wanted = {q.strip() for q in args.only.split(",") if q.strip()}
        unknown = wanted - {q.id for q in questions}
        if unknown:
            print(f"Unknown question ids: {', '.join(sorted(unknown))}", file=sys.stderr)
            return 2
        questions = [q for q in questions if q.id in wanted]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    if any(m not in MODES for m in modes):
        print("--modes takes 'on', 'off' or both.", file=sys.stderr)
        return 2

    if not args.summarize:
        from aegis.api.main import load_corpus
        from aegis.llm import get_llm_provider
        from aegis.services.datasets import load_sample_dataset
        from aegis.services.runs import RunManager

        truth = Truth(settings.sample_dataset, EVAL / "fleet_snapshot_rul.csv")
        judge = get_llm_provider(settings)
        print(f"Model: {settings.provider} / {settings.model}. Loading documents...")
        load_corpus()
        manager = RunManager(settings=settings)
        dataset = load_sample_dataset(settings)
        RUNS.mkdir(parents=True, exist_ok=True)
        try:
            for mode in modes:
                for q in questions:
                    out = RUNS / f"{q.id}.{mode}.json"
                    if out.exists() and not args.rerun:
                        saved = json.loads(out.read_text(encoding="utf-8"))
                        if saved.get("status") in ("completed", "waiting_approval") and saved.get("answer"):
                            print(f"  {q.id:<18} verifier {mode:<3} already done")
                            continue
                    stop = run_one(manager, dataset, q, mode, truth, judge, out, settings.task_timeout_s)
                    if stop:
                        print(f"\nStopped: {stop}\nRun the script again later to continue where it stopped.")
                        return 1
        finally:
            manager.shutdown()

    write_summary(summarize, settings)
    return 0


def run_one(manager, dataset, q, mode, truth, judge, out: Path, timeout_s: int) -> str | None:
    from aegis.evaluation.grading import grade_run

    t0 = time.monotonic()
    run = manager.submit(query=q.question, dataset=dataset, require_approval=False, verify_claims=MODES[mode])
    print(f"  {q.id:<18} verifier {mode:<3} {run.id} ...", end="", flush=True)
    while run.status.value not in FINISHED:
        if time.monotonic() - t0 > timeout_s + 120:
            manager.cancel(run.id)
            break
        time.sleep(2)
    detail = run.detail()
    status = detail["status"]
    if status not in ("completed", "waiting_approval"):
        error = detail.get("error") or status
        print(f" {status}: {error}")
        row = {"question_id": q.id, "run_id": run.id, "status": status, "verify_claims": MODES[mode], "error": error, "answer": []}
        out.write_text(json.dumps(row, indent=2), encoding="utf-8")
        if "429" in str(error) or "quota" in str(error).lower():
            return "the model's rate limit or quota was reached."
        return None
    row = None
    for attempt in range(3):
        try:
            row = grade_run(q, detail, truth, judge)
            break
        except Exception as exc:  # grading calls the model too; network blips happen
            if "429" in str(exc) or "quota" in str(exc).lower():
                print(f" grading stopped: {exc}")
                return "the model's rate limit or quota was reached while grading."
            print(f" grading attempt {attempt + 1} failed ({type(exc).__name__}: {exc}); retrying ...", end="", flush=True)
            time.sleep(15)
    if row is None:
        print(" grading failed three times; this question will run again next time.")
        return None
    out.write_text(json.dumps(row, indent=2), encoding="utf-8")
    acc = row["accuracy"]
    support = row["support"] or {}
    print(
        f" {time.monotonic() - t0:.0f} s | answer {support.get('supported', 0)}/{support.get('statements', 0)} supported"
        f" | {row['numbers']['unsupported']}/{row['numbers']['stated']} numbers unsupported"
        f" | {'correct' if acc.get('correct') else 'not correct'}"
    )
    return None


def write_summary(summarize, settings) -> None:
    rows = {m: [] for m in MODES}
    for path in sorted(RUNS.glob("*.json")):
        mode = path.stem.rsplit(".", 1)[-1]
        if mode in rows:
            rows[mode].append(json.loads(path.read_text(encoding="utf-8")))
    if not any(rows.values()):
        print("No graded runs yet.")
        return
    questions = json.loads((EVAL / "questions.json").read_text(encoding="utf-8"))
    results = {
        "generated_at": datetime.now(UTC).isoformat(),
        "provider": settings.provider,
        "model": settings.model,
        "method": METHOD,
        "questions": questions,
        "modes": {m: summarize(r) for m, r in rows.items()},
        "rows": [
            {
                "question_id": r["question_id"],
                "mode": m,
                "run_id": r.get("run_id"),
                "status": r.get("status"),
                "error": r.get("error"),
                "answer": r.get("answer", []),
                "support": {k: (r.get("support") or {}).get(k) for k in ("statements", "supported")} if r.get("support") else None,
                "numbers": r.get("numbers"),
                "accuracy": r.get("accuracy"),
                "claims_made": r.get("claims_made"),
                "claims_kept": r.get("claims_kept"),
                "duration_s": (r.get("totals") or {}).get("duration_s"),
            }
            for m, rs in rows.items()
            for r in rs
        ],
    }
    (EVAL / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("\nSummary (verifier on | off):")
    on, off = results["modes"]["on"], results["modes"]["off"]
    for key in ("answered", "answer_support_rate", "unsupported_number_rate", "ranking_top1_correct",
                "ranking_mean_hit_rate", "facts_correct", "documents_correct", "mean_duration_s", "total_tokens"):
        print(f"  {key:<26} {str(on.get(key)):>10} | {off.get(key)}")
    print(f"\nWrote {EVAL / 'results.json'}")


if __name__ == "__main__":
    sys.exit(main())
