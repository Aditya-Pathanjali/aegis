import { Check, Database, FileText, LoaderCircle, X } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useState, type ReactNode } from "react";
import type { TraceEvent } from "../api/client";
import { duration, ROLE_LABEL } from "../lib/format";
import { deriveProgress, type StepState, type ToolCallView } from "../lib/progress";
import { Card, cx, Eyebrow } from "./ui";

export function LiveRun({ events, status }: { events: TraceEvent[]; status: string }) {
  const p = deriveProgress(events, status);
  const active = !["completed", "failed", "cancelled", "rejected", "waiting_approval"].includes(status);
  const elapsed = useElapsed(p.startedAt, active);

  return (
    <Card className="flex flex-col gap-5 p-5 sm:p-6" aria-live="polite">
      <div className="flex flex-wrap items-baseline justify-between gap-3">
        <div className="flex flex-col gap-0.5">
          <Eyebrow>{p.cycle > 1 ? `Re-analysis ${p.cycle - 1}` : "Working on it"}</Eyebrow>
          <h2 className="m-0 font-display text-lg font-semibold">The agents at work</h2>
        </div>
        {elapsed != null && <span className="tabular font-mono text-[13px] text-muted">{duration(elapsed)}</span>}
      </div>

      <ol className="relative m-0 flex list-none flex-col gap-1 p-0">
        <Step state={p.planner} title="Planner" note={p.planner === "done" ? `Split the question into ${p.subtasks.length} subtask${p.subtasks.length === 1 ? "" : "s"}` : "Splitting the question into subtasks"} />
        {p.subtasks.map((s) => (
          <Step
            key={s.id}
            state={s.state}
            title={ROLE_LABEL[s.role] ?? s.role}
            note={s.title}
            extra={
              s.tools.length > 0 && (
                <ul className="m-0 mt-2 flex list-none flex-col gap-1.5 p-0">
                  <AnimatePresence initial={false}>
                    {s.tools.map((t) => (
                      <motion.li
                        key={t.id}
                        layout
                        initial={{ opacity: 0, y: 6 }}
                        animate={{ opacity: 1, y: 0 }}
                        transition={{ duration: 0.3, ease: [0.2, 0.7, 0.2, 1] }}
                      >
                        <ToolRow t={t} />
                      </motion.li>
                    ))}
                  </AnimatePresence>
                </ul>
              )
            }
            after={s.state === "done" && s.findings != null ? `${s.findings} finding${s.findings === 1 ? "" : "s"}` : undefined}
          />
        ))}
        {p.subtasks.length === 0 && p.planner !== "done" && <Step state="pending" title="Specialists" note="Data analyst and researcher, once there is a plan" />}
        <Step state={p.verifier} title="Verifier" note={p.verifierNote || "Checks every claim against the query result or passage it cites"} />
        <Step state={p.writer} title="Writer" note="Writes the answer from the verified claims only" />
        {p.review !== "skipped" && <Step state={p.review} title="Your review" note={p.review === "active" ? "Waiting for you" : "Only if you asked for it, or too few claims check out"} last />}
      </ol>
    </Card>
  );
}

function useElapsed(startedAt: string | null, running: boolean): number | null {
  const [now, setNow] = useState(() => Date.now());
  useEffect(() => {
    if (!running) return;
    const t = window.setInterval(() => setNow(Date.now()), 500);
    return () => window.clearInterval(t);
  }, [running]);
  if (!startedAt) return null;
  return Math.max(0, (now - new Date(startedAt).getTime()) / 1000);
}

function Step({ state, title, note, extra, after, last }: { state: StepState; title: string; note: string; extra?: ReactNode; after?: string; last?: boolean }) {
  return (
    <li className="relative grid grid-cols-[28px_minmax(0,1fr)] gap-3 pb-3">
      {!last && <span aria-hidden className={cx("absolute top-7 bottom-0 left-[13px] w-px", state === "done" ? "bg-accent/50" : "bg-line")} />}
      <StateDot state={state} />
      <div className="min-w-0 pt-0.5">
        <div className="flex flex-wrap items-baseline gap-x-2">
          <span className={cx("font-semibold", state === "pending" ? "text-muted" : "text-ink")}>{title}</span>
          <span className={cx("text-[13px]", state === "active" ? "text-ink" : "text-muted")}>{note}</span>
          {after && <span className="font-mono text-[11.5px] text-accent-ink">{after}</span>}
        </div>
        {extra}
      </div>
    </li>
  );
}

function StateDot({ state }: { state: StepState }) {
  const label = { pending: "Not started", active: "In progress", done: "Done", skipped: "Skipped", failed: "Stopped" }[state];
  return (
    <span role="img" aria-label={label} className="relative z-[1] mt-0.5 inline-flex size-[27px] items-center justify-center">
      {state === "active" && <motion.span className="absolute inset-0 rounded-full bg-accent/20" animate={{ scale: [1, 1.35, 1], opacity: [0.7, 0, 0.7] }} transition={{ duration: 1.8, repeat: Infinity }} />}
      <span
        className={cx(
          "relative inline-flex size-[22px] items-center justify-center rounded-full border transition-colors duration-300",
          state === "done" && "border-accent bg-accent text-white dark:text-[#0a111c]",
          state === "active" && "border-accent bg-card text-accent",
          state === "pending" && "border-line bg-card",
          state === "skipped" && "border-line bg-card-2 text-muted",
          state === "failed" && "border-warn bg-warn-soft text-warn",
        )}
      >
        {state === "done" && <Check className="size-3.5" strokeWidth={2.6} />}
        {state === "active" && <LoaderCircle className="size-3.5 animate-spin" />}
        {state === "failed" && <X className="size-3.5" strokeWidth={2.6} />}
        {state === "skipped" && <span className="h-px w-2.5 bg-muted" />}
      </span>
    </span>
  );
}

function ToolRow({ t }: { t: ToolCallView }) {
  const isDoc = t.tool === "rag_search";
  const text = t.sql ?? (t.query ? `“${t.query}”` : t.tool === "describe_dataset" ? "Describe the dataset: columns, types and statistics" : t.tool);
  const result = !t.ok
    ? "refused"
    : t.rows != null
      ? `${t.rows} row${t.rows === 1 ? "" : "s"}${t.truncated ? ", cut short" : ""}`
      : t.passages != null
        ? `${t.passages} passage${t.passages === 1 ? "" : "s"}`
        : "done";
  return (
    <div className={cx("grid grid-cols-[18px_minmax(0,1fr)_auto] items-start gap-2 rounded-[9px] border px-2.5 py-2", t.ok ? "border-line-soft bg-card-2" : "border-warn-line bg-warn-soft")}>
      {isDoc ? <FileText className="mt-0.5 size-4 text-muted" aria-hidden /> : <Database className="mt-0.5 size-4 text-muted" aria-hidden />}
      <code className="line-clamp-2 font-mono text-[12px] leading-snug break-words text-ink" title={t.error ?? text}>
        {t.ok ? text : t.error ?? text}
      </code>
      <span className={cx("font-mono text-[11.5px] whitespace-nowrap", t.ok ? "text-muted" : "text-warn-ink")}>{result}</span>
    </div>
  );
}
