import { ExternalLink, TriangleAlert } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useMemo, useState, type ReactNode } from "react";
import { cellMatches, claimNumbers, type ClaimNumber } from "../lib/numbers";
import { sqlOutput, sqlText, type ClaimNode, type SourceNode, type Trace } from "../lib/trace";
import { ClaimIcon, claimStateLabel, SourceIcon } from "./EvidenceTrace";
import { Badge, Card, cx, Eyebrow } from "./ui";

export function ClaimDetail({ trace, claim }: { trace: Trace; claim: ClaimNode }) {
  // SQL results first: they are the most direct evidence for a number.
  const order = { sql: 0, doc: 1, describe: 2, tool: 3 } as const;
  const sources = claim.sourceIds
    .map((id) => trace.sources.find((s) => s.id === id))
    .filter((s): s is SourceNode => Boolean(s))
    .sort((a, b) => order[a.kind] - order[b.kind]);
  const [tab, setTab] = useState(0);
  const current = sources[Math.min(tab, Math.max(0, sources.length - 1))];
  const numbers = useMemo(() => claimNumbers(claim.text), [claim.text]);
  const usedIn = trace.answer.filter((a) => claim.answerIds.includes(a.id));
  const bad = claim.state === "rejected" || claim.state === "contradicted";

  return (
    <Card className="flex flex-col gap-4 p-5 sm:p-6">
      <AnimatePresence mode="wait" initial={false}>
        <motion.div
          key={claim.index}
          initial={{ opacity: 0, x: 12 }}
          animate={{ opacity: 1, x: 0 }}
          exit={{ opacity: 0, x: -12 }}
          transition={{ duration: 0.22, ease: [0.2, 0.7, 0.2, 1] }}
          className="flex flex-col gap-4"
        >
          <div className="flex items-start gap-3">
            <ClaimIcon c={claim} className="mt-1 size-7" />
            <div className="flex min-w-0 flex-col gap-1">
              <Eyebrow className={bad ? "text-warn-ink" : claim.state === "verified" ? "text-accent-ink" : ""}>
                Claim {claim.index + 1} · {claimStateLabel(claim)}
              </Eyebrow>
              <p className="m-0 text-[16px] leading-relaxed text-pretty">{claim.text}</p>
            </div>
          </div>

          <div className={cx("flex flex-col gap-2 rounded-[12px] border px-4 py-3", bad ? "border-warn-line bg-warn-soft" : "border-line-soft bg-card-2")}>
            <span className={cx("text-[13px] font-semibold", bad ? "text-warn-ink" : "text-ink")}>
              {claim.state === "verified" ? "Why the verifier kept it" : claim.state === "unchecked" ? "Not checked" : "Why the verifier rejected it"}
            </span>
            {claim.numericMismatch && (
              <span className="flex items-start gap-2 text-[13px] text-warn-ink">
                <TriangleAlert className="mt-0.5 size-4 shrink-0" aria-hidden /> A number in the claim does not appear in the evidence it cites.
              </span>
            )}
            {claim.quote && (
              <span className="text-[13px]">
                Quoted word for word from the evidence: <code className="rounded bg-mark px-1.5 py-0.5 font-mono text-[12px] break-words">{claim.quote}</code>
              </span>
            )}
            {claim.notes && <p className="m-0 text-[13px] text-muted text-pretty">{claim.notes}</p>}
            {!claim.sourceIds.length && <p className="m-0 text-[13px] text-muted">It cites no evidence that exists in this run.</p>}
          </div>

          {sources.length > 0 && (
            <div className="flex flex-col gap-3">
              <div role="tablist" aria-label="Evidence" className="flex flex-wrap gap-1.5">
                {sources.map((s, i) => {
                  const on = s === current;
                  return (
                    <button
                      key={s.id}
                      role="tab"
                      type="button"
                      aria-selected={on}
                      onClick={() => setTab(i)}
                      className={cx(
                        "inline-flex min-h-9 max-w-full items-center gap-2 rounded-[9px] border px-2.5 text-left text-[12.5px] transition-colors cursor-pointer",
                        on ? "border-accent bg-accent-soft text-ink" : "border-line bg-card text-muted hover:text-ink",
                      )}
                    >
                      <span className="truncate font-mono">{s.title}</span>
                    </button>
                  );
                })}
              </div>
              {current && <SourceView source={current} numbers={numbers} quote={claim.quote} />}
            </div>
          )}

          {usedIn.length > 0 && (
            <div className="flex flex-col gap-1.5">
              <Eyebrow>Used in the answer</Eyebrow>
              <ul className="m-0 flex list-none flex-col gap-1.5 p-0">
                {usedIn.map((a) => (
                  <li key={a.id} className="text-[13.5px]">
                    <Badge tone="accent" className="mr-2">{a.label}</Badge>
                    {a.text}
                  </li>
                ))}
              </ul>
            </div>
          )}
        </motion.div>
      </AnimatePresence>
    </Card>
  );
}

function SourceView({ source, numbers, quote }: { source: SourceNode; numbers: ClaimNumber[]; quote: string | null }) {
  if (source.kind === "sql" && source.evidence) {
    const out = sqlOutput(source.evidence);
    return (
      <div className="flex flex-col gap-3">
        <SqlBlock sql={sqlText(source.evidence)} />
        {out?.columns && out.rows && <ResultTable columns={out.columns} rows={out.rows} numbers={numbers} quote={quote} truncated={Boolean(out.truncated)} />}
      </div>
    );
  }
  if (source.kind === "doc" && source.chunk) {
    const url = /^https?:\/\//.test(source.chunk.source) ? source.chunk.source : null;
    return (
      <figure className="m-0 flex flex-col gap-2 rounded-[12px] border border-line-soft bg-card-2 px-4 py-3">
        <blockquote className="m-0 text-[14.5px] leading-relaxed whitespace-pre-line text-pretty">
          <Highlighted text={source.chunk.content} quote={quote} />
        </blockquote>
        <figcaption className="flex flex-wrap items-center gap-2 font-mono text-[11.5px] text-muted">
          <SourceIcon kind="doc" />
          {source.chunk.title}
          {url && (
            <a href={url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 text-accent">
              source <ExternalLink className="size-3" aria-hidden />
            </a>
          )}
        </figcaption>
      </figure>
    );
  }
  if (source.kind === "describe" && source.evidence) return <DescribeView output={source.evidence.output} numbers={numbers} />;
  return (
    <pre className="m-0 max-h-80 overflow-auto rounded-[12px] bg-code-bg px-4 py-3 font-mono text-[12px] leading-relaxed text-code-ink">
      {JSON.stringify(source.evidence?.output ?? null, null, 2)}
    </pre>
  );
}

type DescribeOutput = {
  columns?: string[];
  dtypes?: Record<string, string>;
  null_counts?: Record<string, number>;
  numeric_stats?: Record<string, Record<string, number | null>>;
};

function DescribeView({ output, numbers }: { output: unknown; numbers: ClaimNumber[] }) {
  const o = (output && typeof output === "object" ? output : {}) as DescribeOutput;
  const stats = ["count", "mean", "std", "min", "max"];
  const cols = o.columns ?? [];
  return (
    <div className="flex flex-col gap-2">
      <span className="text-[13px] text-muted">The dataset description the analyst read: one row per column.</span>
      <div className="max-h-96 overflow-auto rounded-[12px] border border-line">
        <table className="w-full border-collapse font-mono text-[12px]">
          <thead className="sticky top-0">
            <tr>
              {["column", "type", "nulls", ...stats].map((h) => (
                <th key={h} scope="col" className="border-b border-line bg-card-2 px-3 py-2 text-right font-medium whitespace-nowrap text-muted first:text-left">
                  {h}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {cols.map((c) => (
              <tr key={c}>
                <td className="border-b border-line-soft px-3 py-1.5 whitespace-nowrap">{c}</td>
                <td className="border-b border-line-soft px-3 py-1.5 text-right text-muted">{o.dtypes?.[c] ?? ""}</td>
                <td className={cx("tabular border-b border-line-soft px-3 py-1.5 text-right", cellMatches(o.null_counts?.[c], numbers) && "bg-mark text-accent-ink")}>
                  {o.null_counts?.[c] ?? ""}
                </td>
                {stats.map((k) => {
                  const v = o.numeric_stats?.[c]?.[k];
                  return (
                    <td key={k} className={cx("tabular border-b border-line-soft px-3 py-1.5 text-right whitespace-nowrap", cellMatches(v, numbers) && "bg-mark font-semibold text-accent-ink")}>
                      {v == null ? "" : Number.isInteger(v) ? v : v.toPrecision(6)}
                    </td>
                  );
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}

const SQL_WORDS =
  /\b(SELECT|FROM|WHERE|GROUP BY|ORDER BY|PARTITION BY|AS|AND|OR|NOT|IN|IS|NULL|JOIN|LEFT|INNER|ON|WITH|DESC|ASC|LIMIT|HAVING|DISTINCT|CASE|WHEN|THEN|ELSE|END|OVER|BETWEEN|COUNT|AVG|MAX|MIN|SUM|ROW_NUMBER|LAG|LEAD|ROUND|ABS)\b/gi;

function SqlBlock({ sql: raw }: { sql: string }) {
  const sql = raw.trim();
  const parts: ReactNode[] = [];
  let last = 0;
  for (const m of sql.matchAll(SQL_WORDS)) {
    const i = m.index ?? 0;
    if (i > last) parts.push(sql.slice(last, i));
    parts.push(
      <span key={i} className="text-[#8fb0ff]">
        {m[0]}
      </span>,
    );
    last = i + m[0].length;
  }
  parts.push(sql.slice(last));
  return (
    <pre className="m-0 overflow-x-auto rounded-[12px] bg-code-bg px-4 py-3 font-mono text-[12.5px] leading-relaxed whitespace-pre-wrap break-words text-code-ink">
      {parts}
    </pre>
  );
}

function rowKey(row: unknown[]): string {
  return JSON.stringify(row).replace(/\s+/g, "");
}

function ResultTable({ columns, rows, numbers, quote, truncated }: { columns: string[]; rows: unknown[][]; numbers: ClaimNumber[]; quote: string | null; truncated: boolean }) {
  const [all, setAll] = useState(false);
  const q = quote?.replace(/\s+/g, "") ?? "";
  const shown = all ? rows : rows.slice(0, 8);
  return (
    <div className="flex flex-col gap-2">
      <div className="overflow-x-auto rounded-[12px] border border-line">
        <table className="w-full border-collapse font-mono text-[12.5px]">
          <thead>
            <tr>
              {columns.map((c) => (
                <th key={c} scope="col" className="border-b border-line bg-card-2 px-3 py-2 text-right font-medium whitespace-nowrap text-muted">
                  {c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {shown.map((row, ri) => {
              const quoted = q.length > 2 && (q.includes(rowKey(row).slice(1, -1)) || rowKey(row).includes(q.replace(/^\[+|\]+$/g, "")));
              return (
                <tr key={ri} className={cx(quoted && "bg-accent-soft/60")}>
                  {row.map((v, ci) => (
                    <td
                      key={ci}
                      className={cx(
                        "tabular border-b border-line-soft px-3 py-1.5 text-right whitespace-nowrap",
                        cellMatches(v, numbers) && "bg-mark font-semibold text-accent-ink shadow-[inset_0_-2px_0_var(--accent)]",
                      )}
                    >
                      {v === null ? "null" : typeof v === "number" ? String(v) : String(v)}
                    </td>
                  ))}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2 font-mono text-[11.5px] text-muted">
        <span>
          {rows.length} row{rows.length === 1 ? "" : "s"} returned{truncated ? " (cut short to fit the model's limit)" : ""}
          {numbers.length > 0 && " · numbers from the claim are marked"}
        </span>
        {rows.length > 8 && (
          <button type="button" onClick={() => setAll((v) => !v)} className="min-h-8 rounded-md px-2 text-accent hover:bg-accent-soft cursor-pointer">
            {all ? "Show fewer" : `Show all ${rows.length}`}
          </button>
        )}
      </div>
    </div>
  );
}

function Highlighted({ text, quote }: { text: string; quote: string | null }) {
  const i = quote ? text.indexOf(quote) : -1;
  if (!quote || i < 0) return <>{text}</>;
  return (
    <>
      {text.slice(0, i)}
      <mark className="rounded bg-mark px-0.5 text-ink">{quote}</mark>
      {text.slice(i + quote.length)}
    </>
  );
}
