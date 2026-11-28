import { ChevronDown, CircleStop, RotateCcw, Send, ThumbsUp, X } from "lucide-react";
import { AnimatePresence, motion } from "motion/react";
import { useEffect, useMemo, useState } from "react";
import { Link, useParams } from "react-router";
import { ACTIVE_STATUSES, api, ApiError, type ApprovalAction, type RunDetail, type Series, type TraceEvent } from "../api/client";
import { useRunEvents } from "../api/useRunEvents";
import { ClaimDetail } from "../components/ClaimDetail";
import { EvidenceTrace } from "../components/EvidenceTrace";
import { columnLabel, RiseChart } from "../components/Fleet";
import { LiveRun } from "../components/LiveRun";
import { Badge, Button, Card, cx, ErrorBanner, Eyebrow, Skeleton, StatusPill } from "../components/ui";
import { cost, count, duration, ROLE_LABEL, when } from "../lib/format";
import { enginesIn } from "../lib/misc";
import { buildTrace, defaultClaim } from "../lib/trace";

export function RunPage() {
  const { runId } = useParams();
  const [detail, setDetail] = useState<RunDetail | null>(null);
  const [loadError, setLoadError] = useState<{ status: number; message: string } | null>(null);
  const stream = useRunEvents(runId);
  const status = stream.status?.status ?? detail?.status ?? "queued";

  // Load the run, and again whenever its status changes: the report and evidence arrive with it.
  useEffect(() => {
    if (!runId) return;
    let alive = true;
    api
      .run(runId)
      .then((d) => alive && (setDetail(d), setLoadError(null)))
      .catch((e: unknown) => alive && setLoadError({ status: e instanceof ApiError ? e.status : 0, message: e instanceof Error ? e.message : String(e) }));
    return () => {
      alive = false;
    };
  }, [runId, status]);

  if (loadError?.status === 404) {
    return (
      <Card className="flex flex-col items-start gap-3 p-6">
        <h1 className="m-0 font-display text-xl font-semibold">This run doesn't exist</h1>
        <p className="m-0 text-muted">It may have been removed, or the link is wrong.</p>
        <Link to="/" className="text-accent">Ask a new question</Link>
      </Card>
    );
  }
  if (!detail) {
    return loadError ? <ErrorBanner>{loadError.message}</ErrorBanner> : <RunSkeleton />;
  }

  const events = stream.events.length ? stream.events : detail.events ?? [];
  const active = ACTIVE_STATUSES.has(status);
  // While a run works, count its calls and tokens from the live events; the server's totals
  // arrive only with status changes.
  const totals = active ? liveTotals(events) : stream.status?.totals ?? detail.totals;

  return (
    <div className="flex flex-col gap-5">
      <RunHeader detail={detail} status={status} totals={totals} active={active} />
      {(status === "failed" || detail.error) && status !== "completed" && (
        <ErrorBanner>
          <strong className="font-semibold">The run stopped.</strong> {stream.status?.error ?? detail.error}
        </ErrorBanner>
      )}
      {status === "cancelled" && <ErrorBanner>You stopped this run before it finished.</ErrorBanner>}

      <AnimatePresence mode="wait" initial={false}>
        {active || !detail.report ? (
          <motion.div key="live" initial={{ opacity: 0 }} animate={{ opacity: 1 }} exit={{ opacity: 0, y: -8 }} transition={{ duration: 0.25 }}>
            <LiveRun events={events} status={status} />
          </motion.div>
        ) : (
          <motion.div key="report" initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.4, ease: [0.2, 0.7, 0.2, 1] }}>
            <Report detail={detail} status={status} />
          </motion.div>
        )}
      </AnimatePresence>

      <Timeline events={events} />
    </div>
  );
}

function liveTotals(events: TraceEvent[]): RunDetail["totals"] {
  const calls = events.filter((e) => e.call_count > 0);
  const costs = calls.map((e) => e.cost_usd);
  const start = events.find((e) => e.event_type === "run_started")?.timestamp ?? events[0]?.timestamp;
  const last = events[events.length - 1]?.timestamp;
  return {
    llm_calls: calls.reduce((n, e) => n + e.call_count, 0),
    input_tokens: calls.reduce((n, e) => n + e.input_tokens, 0),
    output_tokens: calls.reduce((n, e) => n + e.output_tokens, 0),
    total_tokens: calls.reduce((n, e) => n + e.token_usage, 0),
    cost_usd: costs.some((c) => c == null) ? null : costs.reduce<number>((n, c) => n + (c ?? 0), 0),
    duration_s: start && last ? Math.max(0, (new Date(last).getTime() - new Date(start).getTime()) / 1000) : 0,
  };
}

function RunSkeleton() {
  return (
    <div className="flex flex-col gap-5" aria-busy="true">
      <Skeleton className="h-32" />
      <Skeleton className="h-[420px]" />
    </div>
  );
}

function RunHeader({ detail, status, totals, active }: { detail: RunDetail; status: string; totals: RunDetail["totals"]; active: boolean }) {
  const [stopping, setStopping] = useState(false);
  const facts = [
    detail.dataset?.name,
    totals ? duration(totals.duration_s) : null,
    totals ? `${count(totals.llm_calls)} model calls` : null,
    totals ? `${count(totals.total_tokens)} tokens` : null,
    totals ? cost(totals.cost_usd) : null,
    detail.verify_claims ? null : "verifier off",
  ].filter(Boolean);
  return (
    <Card className="flex flex-wrap items-end justify-between gap-4 p-5 sm:p-6">
      <div className="flex min-w-0 flex-[999_1_420px] flex-col gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <StatusPill status={status} />
          <span className="font-mono text-[11.5px] text-muted">
            {detail.id} · {when(detail.created_at)}
          </span>
        </div>
        <h1 className="m-0 font-display text-[clamp(24px,3vw,32px)] leading-[1.15] font-semibold tracking-[-0.015em] text-balance">{detail.query}</h1>
        <span className="tabular font-mono text-[12px] text-muted">{facts.join(" · ")}</span>
      </div>
      {active && (
        <Button
          variant="danger"
          busy={stopping}
          icon={<CircleStop className="size-4" />}
          onClick={() => {
            setStopping(true);
            api.cancel(detail.id).catch(() => setStopping(false));
          }}
        >
          Stop run
        </Button>
      )}
    </Card>
  );
}

function Report({ detail, status }: { detail: RunDetail; status: string }) {
  const trace = useMemo(() => buildTrace(detail), [detail]);
  const [selected, setSelected] = useState(() => defaultClaim(trace));
  useEffect(() => setSelected(defaultClaim(trace)), [trace]);
  const claim = trace.claims[selected] ?? trace.claims[0];
  const verified = trace.claims.filter((c) => c.state === "verified").length;
  const rejected = trace.claims.filter((c) => c.state === "rejected" || c.state === "contradicted").length;

  return (
    <div className="flex flex-col gap-5">
      {status === "waiting_approval" && <ReviewPanel detail={detail} />}
      <Answer detail={detail} trace={trace} onSelect={setSelected} />

      <Card className="flex flex-col gap-4 bg-card/75 p-5 backdrop-blur-[2px] sm:p-6">
        <div className="flex flex-wrap items-baseline justify-between gap-3">
          <div className="flex flex-col gap-0.5">
            <h2 className="m-0 font-display text-lg font-semibold">Evidence trace</h2>
            <span className="text-[13px] text-muted">Select a claim to follow it from its source to the answer. Dashed lines stop at the verifier.</span>
          </div>
          <div className="flex flex-wrap gap-2">
            <Badge tone="neutral">{trace.sources.length} sources</Badge>
            {trace.verificationSkipped ? (
              <Badge tone="warn">{trace.claims.length} unchecked claims</Badge>
            ) : (
              <>
                <Badge tone="accent">{verified} verified</Badge>
                {rejected > 0 && <Badge tone="warn">{rejected} rejected</Badge>}
              </>
            )}
          </div>
        </div>
        <EvidenceTrace trace={trace} selected={claim?.index ?? 0} onSelect={setSelected} />
      </Card>

      <div className="flex flex-wrap items-start gap-5">
        <div className="min-w-0 flex-[999_1_520px]">{claim && <ClaimDetail key={claim.index} trace={trace} claim={claim} />}</div>
        {detail.dataset?.is_sample && claim && <EnginesCard text={claim.text} />}
      </div>

      {(detail.report?.limitations?.length ?? 0) > 0 && <Limitations items={detail.report?.limitations ?? []} />}
    </div>
  );
}

function Answer({ detail, trace, onSelect }: { detail: RunDetail; trace: ReturnType<typeof buildTrace>; onSelect: (i: number) => void }) {
  const head = trace.answer.find((a) => a.kind === "answer");
  const actions = trace.answer.filter((a) => a.kind === "action");
  return (
    <Card className="flex flex-col gap-4 p-5 sm:p-6">
      <Eyebrow>{trace.verificationSkipped ? "Answer · written from unchecked claims" : "Answer · written from verified claims only"}</Eyebrow>
      {head && (
        <p className="m-0 font-display text-[clamp(19px,2.2vw,23px)] leading-[1.35] font-medium text-pretty">
          {head.text} <Cites idx={head.claimIdx} onSelect={onSelect} />
        </p>
      )}
      {actions.length > 0 && (
        <ol className="m-0 flex flex-col gap-2 pl-5 text-[14.5px]">
          {actions.map((a) => (
            <li key={a.id} className="pl-1 text-pretty">
              {a.text} <Cites idx={a.claimIdx} onSelect={onSelect} />
            </li>
          ))}
        </ol>
      )}
      {detail.report?.technical_recommendation && typeof detail.report.technical_recommendation["urgency"] === "string" && (
        <span className="text-[12.5px] text-muted">Urgency given by the writer: {String(detail.report.technical_recommendation["urgency"])}</span>
      )}
    </Card>
  );
}

function Cites({ idx, onSelect }: { idx: number[]; onSelect: (i: number) => void }) {
  if (!idx.length) return <span className="ml-1 align-middle font-mono text-[11px] text-warn-ink">[no citation]</span>;
  return (
    <span className="ml-1 inline-flex flex-wrap gap-1 align-middle">
      {idx.map((i) => (
        <button
          key={i}
          type="button"
          onClick={() => onSelect(i)}
          aria-label={`Show claim ${i + 1}`}
          className="inline-flex h-6 min-w-7 items-center justify-center rounded-md bg-accent-soft px-1.5 font-mono text-[11px] font-semibold text-accent-ink transition-colors hover:bg-accent hover:text-white cursor-pointer"
        >
          C{i + 1}
        </button>
      ))}
    </span>
  );
}

function ReviewPanel({ detail }: { detail: RunDetail }) {
  const [mode, setMode] = useState<"idle" | "note">("idle");
  const [note, setNote] = useState("");
  const [busy, setBusy] = useState<ApprovalAction | null>(null);
  const [error, setError] = useState<string | null>(null);
  const left = Math.max(0, (detail.max_reanalyses ?? 0) - (detail.retry_count ?? 0));

  async function decide(action: ApprovalAction) {
    setBusy(action);
    setError(null);
    try {
      await api.decide(detail.id, action, action === "request_reanalysis" ? note : undefined);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setBusy(null);
    }
  }

  return (
    <Card className="flex flex-col gap-4 border-warn-line bg-warn-soft p-5 sm:p-6">
      <div className="flex flex-col gap-1">
        <h2 className="m-0 font-display text-lg font-semibold text-warn-ink">Waiting for your review</h2>
        <p className="m-0 text-[14px] text-ink text-pretty">{detail.approval?.reason}</p>
      </div>
      <AnimatePresence initial={false}>
        {mode === "note" && (
          <motion.div initial={{ height: 0, opacity: 0 }} animate={{ height: "auto", opacity: 1 }} exit={{ height: 0, opacity: 0 }} className="overflow-hidden">
            <label htmlFor="review-note" className="mb-1.5 block text-[13px] font-medium">
              What should the agents do differently?
            </label>
            <textarea
              id="review-note"
              rows={3}
              maxLength={2000}
              value={note}
              onChange={(e) => setNote(e.target.value)}
              placeholder="For example: rank engines by the trend in sensor_11, not by how long they have run."
              className="w-full resize-y rounded-[10px] border border-warn-line bg-card px-3 py-2 text-[14px] text-ink focus:border-accent focus:shadow-[0_0_0_4px_var(--accent-soft)] focus:outline-none"
            />
          </motion.div>
        )}
      </AnimatePresence>
      {error && <ErrorBanner>{error}</ErrorBanner>}
      <div className="flex flex-wrap items-center gap-2">
        <Button variant="primary" busy={busy === "approve"} disabled={busy !== null} icon={<ThumbsUp className="size-4" />} onClick={() => void decide("approve")}>
          Approve
        </Button>
        {mode === "idle" ? (
          <Button disabled={busy !== null || left === 0} icon={<RotateCcw className="size-4" />} onClick={() => setMode("note")}>
            Send back with a note
          </Button>
        ) : (
          <Button busy={busy === "request_reanalysis"} disabled={busy !== null} icon={<Send className="size-4" />} onClick={() => void decide("request_reanalysis")}>
            Send back
          </Button>
        )}
        <Button variant="danger" busy={busy === "reject"} disabled={busy !== null} icon={<X className="size-4" />} onClick={() => void decide("reject")}>
          Reject
        </Button>
        <span className="text-[12.5px] text-muted">
          {left === 0 ? "It has been sent back the maximum number of times." : `You can send it back ${left} more time${left === 1 ? "" : "s"}.`}
        </span>
      </div>
    </Card>
  );
}

function EnginesCard({ text }: { text: string }) {
  const [series, setSeries] = useState<Series | null>(null);
  useEffect(() => {
    api.series("sensor_11").then(setSeries).catch(() => setSeries(null));
  }, []);
  if (!series) return null;
  const valid = new Set(series.units.map((u) => u.unit_number));
  const lit = enginesIn(text, valid);
  return (
    <Card className="flex min-w-0 flex-[1_1_300px] flex-col gap-3 p-5">
      <div className="flex flex-col gap-0.5">
        <h2 className="m-0 font-display text-base font-semibold">Engines in this claim</h2>
        <span className="text-[12.5px] text-muted">
          {lit.length ? `Engine${lit.length === 1 ? "" : "s"} ${lit.join(", ")} against the fleet` : "This claim names no engine"} · rise in {columnLabel(series.column)}, from the data
        </span>
      </div>
      <RiseChart series={series} lit={lit} />
    </Card>
  );
}

function Limitations({ items }: { items: string[] }) {
  const [open, setOpen] = useState(false);
  return (
    <Card className="p-0">
      <button type="button" aria-expanded={open} onClick={() => setOpen((v) => !v)} className="flex w-full items-center justify-between gap-3 px-5 py-4 text-left cursor-pointer">
        <span className="font-display text-base font-semibold">Limitations the agents reported ({items.length})</span>
        <ChevronDown className={cx("size-4 transition-transform", open && "rotate-180")} aria-hidden />
      </button>
      <AnimatePresence initial={false}>
        {open && (
          <motion.ul initial={{ height: 0, opacity: 0 }} animate={{ height: "auto", opacity: 1 }} exit={{ height: 0, opacity: 0 }} className="m-0 flex list-disc flex-col gap-1.5 overflow-hidden px-10 pb-5 text-[13.5px] text-muted">
            {items.map((t, i) => (
              <li key={i} className="text-pretty">{t}</li>
            ))}
          </motion.ul>
        )}
      </AnimatePresence>
    </Card>
  );
}

function Timeline({ events }: { events: TraceEvent[] }) {
  const [open, setOpen] = useState(false);
  const t0 = events[0] ? new Date(events[0].timestamp ?? 0).getTime() : 0;
  return (
    <Card className="p-0">
      <button type="button" aria-expanded={open} onClick={() => setOpen((v) => !v)} className="flex w-full items-center justify-between gap-3 px-5 py-4 text-left cursor-pointer">
        <span className="font-display text-base font-semibold">How the run went ({events.length} steps)</span>
        <ChevronDown className={cx("size-4 transition-transform", open && "rotate-180")} aria-hidden />
      </button>
      <AnimatePresence initial={false}>
        {open && (
          <motion.ol initial={{ height: 0, opacity: 0 }} animate={{ height: "auto", opacity: 1 }} exit={{ height: 0, opacity: 0 }} className="m-0 flex list-none flex-col overflow-hidden px-5 pb-4">
            {events.map((e) => (
              <li key={e.event_id} className="grid grid-cols-[64px_120px_minmax(0,1fr)] gap-3 border-t border-line-soft py-2 text-[13px] max-sm:grid-cols-[56px_minmax(0,1fr)]">
                <span className="tabular font-mono text-[11.5px] text-muted">+{((new Date(e.timestamp ?? 0).getTime() - t0) / 1000).toFixed(1)} s</span>
                <span className="font-mono text-[11.5px] text-muted max-sm:hidden">{e.agent_role ? ROLE_LABEL[e.agent_role] ?? e.agent_role : "Aegis"}</span>
                <span className="min-w-0 break-words">{e.message}</span>
              </li>
            ))}
          </motion.ol>
        )}
      </AnimatePresence>
    </Card>
  );
}
