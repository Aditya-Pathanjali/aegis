import { Check, Minus, X } from "lucide-react";
import { motion } from "motion/react";
import { Link } from "react-router";
import { api, type EvalRow, type EvalSummary, type Evaluation } from "../api/client";
import { Card, cx, ErrorBanner, Eyebrow, Skeleton } from "../components/ui";
import { count, duration, when } from "../lib/format";
import { useLoad } from "../lib/misc";

const pct = (v: number | null | undefined) => (v == null ? "–" : `${Math.round(v * 100)}%`);

export function ResultsPage() {
  const ev = useLoad(api.evaluation);
  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-col gap-1">
        <h1 className="m-0 font-display text-[clamp(26px,3.2vw,34px)] font-semibold tracking-[-0.015em]">Does the verifier help?</h1>
        <p className="m-0 max-w-[72ch] text-muted text-pretty">
          The same questions, answered twice: once with the verifier checking every claim, once with claims going to the writer unchecked.
          Both answers are graded the same way.
        </p>
      </div>
      {ev.error && <ErrorBanner>{ev.error}</ErrorBanner>}
      {ev.loading && <Skeleton className="h-80" />}
      {ev.data === null && !ev.loading && !ev.error && <NotMeasured />}
      {ev.data && <Results ev={ev.data} />}
    </div>
  );
}

function NotMeasured() {
  return (
    <Card className="flex flex-col gap-3 p-6">
      <Eyebrow>Not measured yet</Eyebrow>
      <p className="m-0 text-[15px] text-pretty">No evaluation has been run, so there are no numbers to show. To measure, run this from the project folder:</p>
      <pre className="m-0 overflow-x-auto rounded-[10px] bg-code-bg px-4 py-3 font-mono text-[13px] text-code-ink">uv run python scripts/evaluate.py</pre>
    </Card>
  );
}

function Results({ ev }: { ev: Evaluation }) {
  const on = ev.modes?.["on"];
  const off = ev.modes?.["off"];
  const qs = ev.questions ?? [];
  const rows = ev.rows ?? [];
  const questions = new Map(qs.map((q) => [q.id, q]));
  return (
    <>
      <span className="font-mono text-[12px] text-muted">
        {ev.provider} · {ev.model} · measured {when(ev.generated_at)} · {on?.answered ?? 0} + {off?.answered ?? 0} answered runs
        {(on?.failed ?? 0) + (off?.failed ?? 0) > 0 ? ` · ${(on?.failed ?? 0) + (off?.failed ?? 0)} failed, not scored` : ""}
      </span>

      <div className="grid gap-4 md:grid-cols-2">
        <Compare
          title="Answer statements the evidence supports"
          note="Each statement of the final answer, checked against everything that run gathered. Higher is better."
          on={on?.answer_support_rate}
          off={off?.answer_support_rate}
          detail={(s) => `${s?.answer_statements_supported ?? 0} of ${s?.answer_statements ?? 0} statements`}
          onS={on}
          offS={off}
        />
        <Compare
          title="Numbers in the answer found nowhere in the evidence"
          note="Counted without a model: a number the answer states that no query result or passage contains. Lower is better."
          on={on?.unsupported_number_rate}
          off={off?.unsupported_number_rate}
          detail={(s) => `${s?.numbers_unsupported ?? 0} of ${s?.numbers_stated ?? 0} numbers`}
          onS={on}
          offS={off}
          lowerIsBetter
        />
      </div>

      <p className="m-0 max-w-[90ch] text-[13px] text-muted text-pretty">
        Read these with care: {ev.questions?.length ?? 0} questions, each answered once per mode, so a difference of a few points can be chance.
        And "unsupported" means the evidence the run gathered doesn't show it, not that it is false: an agent can state a true number it never
        queried.
      </p>

      <Card className="flex flex-col gap-4 p-5 sm:p-6">
        <h2 className="m-0 font-display text-lg font-semibold">Is the answer right?</h2>
        <div className="grid gap-3 sm:grid-cols-3">
          <Score label="Most urgent engine named first" sub="Against NASA's true remaining life" on={`${on?.ranking_top1_correct ?? 0}/${on?.ranking_questions ?? 0}`} off={`${off?.ranking_top1_correct ?? 0}/${off?.ranking_questions ?? 0}`} />
          <Score label="Data facts correct" sub="Against values computed from the CSV" on={`${on?.facts_correct ?? 0}/${on?.fact_questions ?? 0}`} off={`${off?.facts_correct ?? 0}/${off?.fact_questions ?? 0}`} />
          <Score label="Document answers correct" sub="By required terms" on={`${on?.documents_correct ?? 0}/${on?.document_questions ?? 0}`} off={`${off?.documents_correct ?? 0}/${off?.document_questions ?? 0}`} />
        </div>
        <p className="m-0 text-[13px] text-muted">
          Ranking overlap with the truly most urgent engines: {pct(on?.ranking_mean_hit_rate)} with the verifier, {pct(off?.ranking_mean_hit_rate)} without.
          The verifier checks that claims match the evidence; it can't make a weak analysis right.
        </p>
      </Card>

      <Card className="flex flex-col gap-3 p-5 sm:p-6">
        <h2 className="m-0 font-display text-lg font-semibold">What it costs</h2>
        <div className="grid gap-3 sm:grid-cols-3">
          <Score label="Average run time" on={duration(on?.mean_duration_s)} off={duration(off?.mean_duration_s)} />
          <Score label="Model calls" on={count(on?.total_llm_calls)} off={count(off?.total_llm_calls)} />
          <Score label="Tokens" on={count(on?.total_tokens)} off={count(off?.total_tokens)} />
        </div>
        {on && on.claims_kept != null && (
          <p className="m-0 text-[13px] text-muted">
            With the verifier on, the agents made {on.claims_made} claims and the verifier kept {on.claims_kept}.
          </p>
        )}
      </Card>

      <Card className="flex flex-col gap-3 p-5 sm:p-6">
        <h2 className="m-0 font-display text-lg font-semibold">Question by question</h2>
        <div className="overflow-x-auto rounded-[12px] border border-line">
          <table className="w-full border-collapse text-[13px]">
            <thead>
              <tr className="bg-card-2 text-left text-muted">
                <th scope="col" className="px-3 py-2 font-medium">Question</th>
                <th scope="col" className="px-3 py-2 font-medium whitespace-nowrap">Verifier on</th>
                <th scope="col" className="px-3 py-2 font-medium whitespace-nowrap">Verifier off</th>
              </tr>
            </thead>
            <tbody>
              {qs.map((q) => (
                <tr key={q.id} className="border-t border-line-soft align-top">
                  <td className="px-3 py-2.5">
                    <span className="block text-pretty">{questions.get(q.id)?.question}</span>
                    <span className="font-mono text-[11px] text-muted">{q.type}</span>
                  </td>
                  <RowCell row={rows.find((r) => r.question_id === q.id && r.mode === "on")} />
                  <RowCell row={rows.find((r) => r.question_id === q.id && r.mode === "off")} />
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="m-0 text-[12.5px] text-muted">Each run opens in the app when Aegis runs from the folder the evaluation ran in.</p>
      </Card>

      <Card className="flex flex-col gap-2 p-5 sm:p-6">
        <h2 className="m-0 font-display text-base font-semibold">How this was measured</h2>
        <p className="m-0 text-[13.5px] text-muted text-pretty">{ev.method}</p>
      </Card>
    </>
  );
}

function Compare({ title, note, on, off, detail, onS, offS, lowerIsBetter }: {
  title: string; note: string; on: number | null | undefined; off: number | null | undefined;
  detail: (s: EvalSummary | undefined) => string; onS?: EvalSummary; offS?: EvalSummary; lowerIsBetter?: boolean;
}) {
  return (
    <Card className="flex flex-col gap-4 p-5 sm:p-6">
      <div className="flex flex-col gap-1">
        <h2 className="m-0 font-display text-base font-semibold">{title}</h2>
        <span className="text-[12.5px] text-muted">{note}</span>
      </div>
      <Bar label="Verifier on" value={on} detail={detail(onS)} tone="accent" />
      <Bar label="Verifier off" value={off} detail={detail(offS)} tone="muted" />
      {on != null && off != null && (
        <span className="text-[13px] font-medium">
          {on === off ? "No difference." : (lowerIsBetter ? on < off : on > off) ? `Better with the verifier, by ${Math.abs(Math.round((on - off) * 100))} points.` : `Worse with the verifier, by ${Math.abs(Math.round((on - off) * 100))} points.`}
        </span>
      )}
    </Card>
  );
}

function Bar({ label, value, detail, tone }: { label: string; value: number | null | undefined; detail: string; tone: "accent" | "muted" }) {
  return (
    <div className="flex flex-col gap-1.5">
      <div className="flex items-baseline justify-between gap-2">
        <span className="text-[13px] font-medium">{label}</span>
        <span className="tabular font-display text-2xl font-semibold">{pct(value)}</span>
      </div>
      <div className="h-2.5 rounded-full bg-line-soft">
        <motion.div
          className={cx("h-full rounded-full", tone === "accent" ? "bg-accent" : "bg-thread")}
          initial={{ width: 0 }}
          animate={{ width: `${Math.round((value ?? 0) * 100)}%` }}
          transition={{ duration: 0.9, ease: [0.2, 0.7, 0.2, 1] }}
        />
      </div>
      <span className="font-mono text-[11.5px] text-muted">{detail}</span>
    </div>
  );
}

function Score({ label, sub, on, off }: { label: string; sub?: string; on: string; off: string }) {
  return (
    <div className="flex flex-col gap-2 rounded-[12px] border border-line-soft bg-card-2 px-4 py-3">
      <div className="flex flex-col">
        <span className="text-[13px] font-medium">{label}</span>
        {sub && <span className="text-[12px] text-muted">{sub}</span>}
      </div>
      <div className="flex items-baseline gap-4">
        <span className="flex flex-col"><span className="tabular font-display text-xl font-semibold text-accent-ink">{on}</span><span className="font-mono text-[11px] text-muted">verifier on</span></span>
        <span className="flex flex-col"><span className="tabular font-display text-xl font-semibold">{off}</span><span className="font-mono text-[11px] text-muted">verifier off</span></span>
      </div>
    </div>
  );
}

function RowCell({ row }: { row: EvalRow | undefined }) {
  if (!row) return <td className="px-3 py-2.5 text-muted">not run</td>;
  if (row.status !== "completed" && row.status !== "waiting_approval") {
    return <td className="px-3 py-2.5 text-warn-ink">{row.status}{row.error ? `: ${row.error.slice(0, 80)}` : ""}</td>;
  }
  const correct = row.accuracy?.["correct"] === true;
  const named = Array.isArray(row.accuracy?.["named"]) ? (row.accuracy?.["named"] as number[]) : null;
  return (
    <td className="px-3 py-2.5">
      <div className="flex flex-col gap-1">
        <span className={cx("inline-flex items-center gap-1.5 font-medium", correct ? "text-accent-ink" : "text-warn-ink")}>
          {correct ? <Check className="size-4" aria-hidden /> : row.accuracy ? <X className="size-4" aria-hidden /> : <Minus className="size-4" aria-hidden />}
          {correct ? "correct" : "not correct"}
        </span>
        {named && <span className="font-mono text-[11.5px] text-muted">named engines {named.slice(0, 5).join(", ") || "none"}</span>}
        <span className="font-mono text-[11.5px] text-muted">
          {row.support ? `${row.support["supported"] ?? 0}/${row.support["statements"] ?? 0} supported` : ""}
          {row.numbers ? ` · ${String(row.numbers["unsupported"] ?? 0)}/${String(row.numbers["stated"] ?? 0)} numbers unsupported` : ""}
        </span>
        {row.run_id && (
          <Link to={`/runs/${row.run_id}`} className="font-mono text-[11.5px] text-accent no-underline hover:underline">
            {row.run_id}
          </Link>
        )}
      </div>
    </td>
  );
}
