import { Check, Database, FileText, Table2, Wrench, X } from "lucide-react";
import { motion } from "motion/react";
import { useCallback, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import type { AnswerNode, ClaimNode, SourceKind, Trace } from "../lib/trace";
import { cx } from "./ui";

type Props = { trace: Trace; selected: number; onSelect: (claim: number) => void };

type PathSpec = { key: string; d: string; claim: number; dead: boolean; end?: { x: number; y: number } };

export function EvidenceTrace(props: Props) {
  if (!props.trace.claims.length) {
    return <p className="m-0 rounded-[12px] border border-dashed border-line px-4 py-6 text-center text-muted">The agents made no claims, so there is nothing to trace.</p>;
  }
  return (
    <>
      <div className="hidden lg:block">
        <TraceBoard {...props} />
      </div>
      <div className="lg:hidden">
        <TraceList {...props} />
      </div>
    </>
  );
}

function curve(a: { x: number; y: number }, b: { x: number; y: number }): string {
  const mx = (a.x + b.x) / 2;
  return `M${a.x},${a.y} C${mx},${a.y} ${mx},${b.y} ${b.x},${b.y}`;
}

function TraceBoard({ trace, selected, onSelect }: Props) {
  const wrap = useRef<HTMLDivElement>(null);
  const nodes = useRef(new Map<string, HTMLElement>());
  const [paths, setPaths] = useState<PathSpec[]>([]);
  const [size, setSize] = useState({ w: 0, h: 0 });
  const [hover, setHover] = useState<number | null>(null);
  const active = hover ?? selected;

  const ref = (key: string) => (el: HTMLElement | null) => {
    if (el) nodes.current.set(key, el);
    else nodes.current.delete(key);
  };

  const measure = useCallback(() => {
    const box = wrap.current?.getBoundingClientRect();
    if (!box || box.width === 0) return;
    const at = (key: string, side: "l" | "r") => {
      const r = nodes.current.get(key)?.getBoundingClientRect();
      return r ? { x: (side === "r" ? r.right : r.left) - box.left, y: r.top + r.height / 2 - box.top } : null;
    };
    const out: PathSpec[] = [];
    for (const c of trace.claims) {
      const cl = at(`c:${c.index}`, "l");
      const cr = at(`c:${c.index}`, "r");
      for (const sid of c.sourceIds) {
        const s = at(`s:${sid}`, "r");
        if (s && cl) out.push({ key: `${sid}>${c.index}`, d: curve(s, cl), claim: c.index, dead: false });
      }
      if (!cr) continue;
      if (c.state === "rejected" || c.state === "contradicted") {
        out.push({ key: `x${c.index}`, d: `M${cr.x},${cr.y} L${cr.x + 30},${cr.y}`, claim: c.index, dead: true, end: { x: cr.x + 38, y: cr.y } });
      } else {
        for (const aid of c.answerIds) {
          const a = at(`a:${aid}`, "l");
          if (a) out.push({ key: `${c.index}>${aid}`, d: curve(cr, a), claim: c.index, dead: false });
        }
      }
    }
    setPaths(out);
    setSize({ w: box.width, h: box.height });
  }, [trace]);

  useLayoutEffect(() => {
    measure();
    const el = wrap.current;
    if (!el) return;
    const ro = new ResizeObserver(() => measure());
    ro.observe(el);
    void document.fonts?.ready.then(measure);
    return () => ro.disconnect();
  }, [measure]);

  const litSources = new Set(trace.claims[active]?.sourceIds ?? []);
  const litAnswers = new Set(trace.claims[active]?.answerIds ?? []);

  return (
    <div className="flex flex-col gap-3">
      <div className="grid grid-cols-[minmax(0,1fr)_64px_minmax(0,1.25fr)_64px_minmax(0,1fr)] font-mono text-[11.5px] tracking-[0.08em] text-muted uppercase">
        <span>Sources the agents used</span>
        <span />
        <span>Claims they made</span>
        <span />
        <span>The answer</span>
      </div>
      <div ref={wrap} className="relative grid grid-cols-[minmax(0,1fr)_64px_minmax(0,1.25fr)_64px_minmax(0,1fr)] items-start">
        <svg className="pointer-events-none absolute inset-0 overflow-visible" width={size.w} height={size.h} aria-hidden>
          {paths.map((p, i) => {
            const on = p.claim === active;
            return (
              <g key={p.key}>
                <motion.path
                  d={p.d}
                  fill="none"
                  strokeLinecap="round"
                  initial={{ pathLength: 0 }}
                  animate={{ pathLength: 1 }}
                  transition={{ duration: 0.9, delay: 0.1 + i * 0.03, ease: [0.3, 0.6, 0.2, 1] }}
                  className={cx(
                    "transition-[stroke,stroke-width,opacity] duration-300",
                    p.dead ? "stroke-warn" : on ? "stroke-accent" : "stroke-thread",
                  )}
                  strokeWidth={on ? 2.4 : 1.3}
                  strokeDasharray={p.dead ? "4 4" : undefined}
                  opacity={p.dead ? (on ? 1 : 0.7) : on ? 1 : 0.7}
                />
                {p.end && (
                  <path
                    d={`M${p.end.x - 5},${p.end.y - 5} L${p.end.x + 5},${p.end.y + 5} M${p.end.x + 5},${p.end.y - 5} L${p.end.x - 5},${p.end.y + 5}`}
                    className="stroke-warn"
                    strokeWidth={2}
                    strokeLinecap="round"
                  />
                )}
              </g>
            );
          })}
        </svg>

        <div className="flex min-w-0 flex-col gap-2.5">
          {trace.sources.map((s) => (
            <button
              key={s.id}
              ref={ref(`s:${s.id}`)}
              type="button"
              onClick={() => s.claimIdx[0] != null && onSelect(s.claimIdx[0])}
              className={nodeClass(litSources.has(s.id), true)}
            >
              <span className="flex items-center gap-2.5">
                <SourceIcon kind={s.kind} />
                <span className="flex min-w-0 flex-col">
                  <span className="truncate font-semibold">{s.title}</span>
                  <span className="font-mono text-[11.5px] text-muted">{s.meta}</span>
                </span>
              </span>
              <span className="line-clamp-1 font-mono text-[11px] text-muted">{s.preview}</span>
            </button>
          ))}
          {!trace.sources.length && <p className="m-0 text-[13px] text-muted">No claim cited a source that exists.</p>}
        </div>
        <span />
        <div className="flex min-w-0 flex-col gap-2.5">
          {trace.claims.map((c) => (
            <ClaimCard key={c.index} c={c} refCb={ref(`c:${c.index}`)} selected={c.index === selected} lit={c.index === active}
              onClick={() => onSelect(c.index)} onHover={setHover} />
          ))}
        </div>
        <span />
        <div className="flex min-w-0 flex-col gap-2.5">
          {trace.answer.map((a) => (
            <AnswerCard key={a.id} a={a} refCb={ref(`a:${a.id}`)} lit={litAnswers.has(a.id)} onSelect={onSelect} />
          ))}
          {!trace.answer.length && <p className="m-0 text-[13px] text-muted">No answer was written.</p>}
        </div>
      </div>
    </div>
  );
}

function nodeClass(lit: boolean, dimWhenOff: boolean): string {
  return cx(
    "flex w-full flex-col gap-1.5 rounded-[12px] border bg-card px-3 py-2.5 text-left text-ink cursor-pointer",
    "transition-[border-color,box-shadow,opacity,transform] duration-300 hover:-translate-y-px hover:shadow-[0_8px_20px_rgba(11,27,43,.08)]",
    lit ? "border-accent shadow-[0_0_0_3px_var(--accent-soft)]" : "border-line",
    !lit && dimWhenOff && "opacity-60 hover:opacity-100",
  );
}

export function claimStateLabel(c: ClaimNode): string {
  if (c.state === "verified") return "verified";
  if (c.state === "unchecked") return "not checked";
  if (c.state === "contradicted") return "contradicted by the evidence";
  return "rejected by the verifier";
}

export function ClaimIcon({ c, className }: { c: ClaimNode; className?: string }) {
  const ok = c.state === "verified";
  const bad = c.state === "rejected" || c.state === "contradicted";
  return (
    <span
      className={cx(
        "inline-flex size-6 shrink-0 items-center justify-center rounded-full",
        ok && "bg-accent-soft text-accent",
        bad && "bg-warn-soft text-warn",
        c.state === "unchecked" && "bg-card-2 text-muted",
        className,
      )}
    >
      {ok ? <Check className="size-3.5" strokeWidth={2.6} /> : bad ? <X className="size-3.5" strokeWidth={2.6} /> : <span className="h-px w-2.5 bg-muted" />}
    </span>
  );
}

function ClaimCard({ c, refCb, selected, lit, onClick, onHover }: { c: ClaimNode; refCb: (el: HTMLElement | null) => void; selected: boolean; lit: boolean; onClick: () => void; onHover: (i: number | null) => void }) {
  const bad = c.state === "rejected" || c.state === "contradicted";
  return (
    <button
      ref={refCb}
      type="button"
      aria-pressed={selected}
      onClick={onClick}
      onMouseEnter={() => onHover(c.index)}
      onMouseLeave={() => onHover(null)}
      onFocus={() => onHover(c.index)}
      onBlur={() => onHover(null)}
      className={cx(
        nodeClass(lit, false),
        bad && !lit && "border-warn-line bg-warn-soft/60",
        selected && "ring-2 ring-accent ring-offset-2 ring-offset-paper",
      )}
    >
      <span className="flex items-start gap-2.5">
        <ClaimIcon c={c} className="mt-0.5" />
        <span className={cx("min-w-0 text-[13.5px] leading-snug text-pretty", lit ? "" : "line-clamp-3", bad && "text-muted")}>{c.text}</span>
      </span>
      <span className={cx("pl-[34px] font-mono text-[11px]", bad ? "text-warn-ink" : "text-muted")}>
        {claimStateLabel(c)} · {c.sourceIds.length} source{c.sourceIds.length === 1 ? "" : "s"}
        {c.answerIds.length ? ` · used ${c.answerIds.length}×` : ""}
      </span>
    </button>
  );
}

function AnswerCard({ a, refCb, lit, onSelect }: { a: AnswerNode; refCb: (el: HTMLElement | null) => void; lit: boolean; onSelect: (i: number) => void }) {
  const first = a.claimIdx[0];
  const Tag = first != null ? "button" : "div";
  return (
    <Tag
      ref={refCb as (el: HTMLElement | null) => void}
      {...(first != null ? { type: "button" as const, onClick: () => onSelect(first) } : {})}
      className={cx(nodeClass(lit, true), first == null && "cursor-default hover:translate-y-0 hover:shadow-none", a.kind === "answer" && "bg-card")}
    >
      <span className="flex items-center justify-between gap-2 font-mono text-[11px] tracking-[0.06em] text-muted uppercase">
        {a.label}
        {!a.claimIdx.length && <span className="normal-case tracking-normal text-warn-ink">no citations</span>}
      </span>
      <span className={cx("text-[13px] leading-snug text-pretty", a.kind === "answer" && "font-medium", lit ? "" : "line-clamp-4")}>{a.text}</span>
    </Tag>
  );
}

export function SourceIcon({ kind }: { kind: SourceKind }) {
  const Icon = kind === "sql" ? Database : kind === "doc" ? FileText : kind === "describe" ? Table2 : Wrench;
  return (
    <span className={cx("inline-flex size-8 shrink-0 items-center justify-center rounded-[8px]", kind === "doc" ? "bg-card-2" : "bg-accent-soft")}>
      <Icon className={cx("size-4", kind === "doc" ? "text-muted" : "text-accent")} aria-hidden />
    </span>
  );
}

/** Phones and tablets: the same trace as a list, each claim with where it came from and where it went. */
function TraceList({ trace, selected, onSelect }: Props) {
  const title = (id: string) => trace.sources.find((s) => s.id === id)?.title ?? id;
  const answerLabel = (id: string) => trace.answer.find((a) => a.id === id)?.label ?? id;
  return (
    <ol className="m-0 flex list-none flex-col gap-2.5 p-0">
      {trace.claims.map((c) => {
        const bad = c.state === "rejected" || c.state === "contradicted";
        const on = c.index === selected;
        return (
          <li key={c.index}>
            <button
              type="button"
              aria-pressed={on}
              onClick={() => onSelect(c.index)}
              className={cx(nodeClass(on, false), bad && !on && "border-warn-line bg-warn-soft/60")}
            >
              <span className="flex items-start gap-2.5">
                <ClaimIcon c={c} className="mt-0.5" />
                <span className={cx("min-w-0 text-[14px] leading-snug", bad && "text-muted")}>{c.text}</span>
              </span>
              <Chips label="From" items={c.sourceIds.map(title)} />
              {bad ? (
                <span className="pl-[34px] font-mono text-[11.5px] text-warn-ink">{claimStateLabel(c)}: not used in the answer</span>
              ) : (
                <Chips label="Used in" items={c.answerIds.map(answerLabel)} empty="not cited by the answer" />
              )}
            </button>
          </li>
        );
      })}
    </ol>
  );
}

function Chips({ label, items, empty }: { label: string; items: string[]; empty?: string }): ReactNode {
  return (
    <span className="flex flex-wrap items-center gap-1.5 pl-[34px] text-[12px]">
      <span className="font-mono text-[11px] text-muted uppercase">{label}</span>
      {items.length ? (
        items.map((t, i) => (
          <span key={i} className="rounded-full border border-line-soft bg-card-2 px-2 py-0.5 text-[12px]">
            {t}
          </span>
        ))
      ) : (
        <span className="text-muted">{empty ?? "nothing"}</span>
      )}
    </span>
  );
}
