import { motion } from "motion/react";
import { useMemo } from "react";
import type { Series } from "../api/client";
import { cx } from "./ui";

export const SENSOR_NAMES: Record<string, string> = {
  sensor_2: "T24", sensor_3: "T30", sensor_4: "T50", sensor_7: "P30", sensor_8: "Nf", sensor_9: "Nc",
  sensor_11: "Ps30", sensor_12: "phi", sensor_13: "NRf", sensor_14: "NRc", sensor_15: "BPR",
  sensor_17: "htBleed", sensor_20: "W31", sensor_21: "W32",
};

export function columnLabel(col: string): string {
  const sym = SENSOR_NAMES[col];
  return sym ? `${sym} (${col})` : col;
}

function signed(v: number, digits = 2): string {
  return `${v >= 0 ? "+" : "−"}${Math.abs(v).toFixed(digits)}`;
}

/** Ranked bars: how much each engine's reading rose from its first cycles to its latest. */
export function RiseChart({ series, lit = [] }: { series: Series; lit?: number[] }) {
  const rows = useMemo(() => [...series.units].sort((a, b) => b.trend - a.trend), [series]);
  const max = Math.max(1e-9, ...rows.map((u) => Math.abs(u.trend)));
  const digits = max < 0.1 ? 3 : 2;
  return (
    <ol className="flex flex-col gap-1.5" aria-label={`Rise in ${columnLabel(series.column)} by engine`}>
      {rows.map((u, i) => {
        const on = lit.includes(u.unit_number);
        const pct = (Math.abs(u.trend) / max) * 100;
        return (
          <li key={u.unit_number} className="grid grid-cols-[34px_minmax(0,1fr)_64px] items-center gap-2 font-mono text-[11.5px]">
            <span className={cx("tabular", on ? "font-bold text-accent" : "text-ink")}>{u.unit_number}</span>
            <span className="relative h-2 rounded-full bg-line-soft">
              <motion.span
                className={cx("absolute inset-y-0 left-0 rounded-full", u.trend < 0 ? "bg-warn/50" : on ? "bg-accent" : "bg-thread")}
                initial={{ width: 0 }}
                animate={{ width: `${pct}%` }}
                transition={{ duration: 0.8, delay: 0.05 + i * 0.025, ease: [0.2, 0.7, 0.2, 1] }}
              />
            </span>
            <span className="tabular text-right text-muted">{signed(u.trend, digits)}</span>
          </li>
        );
      })}
    </ol>
  );
}

/** One small line chart per engine, all on the same scales so their shapes compare honestly. */
export function FleetGrid({ series, lit = [], sortByTrend = true }: { series: Series; lit?: number[]; sortByTrend?: boolean }) {
  const units = useMemo(
    () => [...series.units].sort((a, b) => (sortByTrend ? b.trend - a.trend : a.unit_number - b.unit_number)),
    [series, sortByTrend],
  );
  const maxCycle = Math.max(1, ...series.units.map((u) => u.last_cycle));
  const span = Math.max(1e-9, series.max - series.min);
  const W = 220;
  const H = 52;
  return (
    <div className="grid grid-cols-[repeat(auto-fill,minmax(min(190px,100%),1fr))] gap-2.5">
      {units.map((u, i) => {
        const on = lit.includes(u.unit_number);
        const d = u.points
          .map((p, j) => {
            const x = 2 + ((p[0] ?? 0) / maxCycle) * (W - 4);
            const y = H - 4 - (((p[1] ?? series.min) - series.min) / span) * (H - 10);
            return `${j ? "L" : "M"}${x.toFixed(1)},${y.toFixed(1)}`;
          })
          .join(" ");
        return (
          <figure
            key={u.unit_number}
            className={cx(
              "m-0 flex flex-col gap-1 rounded-[10px] border px-3 py-2.5 transition-[background-color,border-color,box-shadow] duration-300",
              on ? "border-accent bg-accent-soft/60 shadow-[0_0_0_3px_var(--accent-soft)]" : "border-line-soft bg-card",
            )}
          >
            <figcaption className="flex items-baseline justify-between gap-2 font-mono text-[12px]">
              <span className="font-medium text-ink">Engine {u.unit_number}</span>
              <span className={cx("tabular", on ? "text-accent-ink" : "text-muted")}>{signed(u.trend)}</span>
            </figcaption>
            <svg viewBox={`0 0 ${W} ${H}`} className="h-11 w-full" preserveAspectRatio="none" role="img"
              aria-label={`Engine ${u.unit_number}: ${u.last_cycle} cycles, change ${signed(u.trend)}`}>
              <line x1="0" y1={H - 1} x2={W} y2={H - 1} className="stroke-line-soft" strokeWidth="1" />
              <motion.path
                d={d}
                fill="none"
                className={on ? "stroke-accent" : "stroke-thread"}
                strokeWidth={on ? 2.2 : 1.6}
                strokeLinejoin="round"
                strokeLinecap="round"
                vectorEffect="non-scaling-stroke"
                initial={{ pathLength: 0 }}
                animate={{ pathLength: 1 }}
                transition={{ duration: 1.1, delay: 0.05 + i * 0.03, ease: [0.3, 0.6, 0.2, 1] }}
              />
            </svg>
            <span className="tabular font-mono text-[11px] text-muted">
              {u.last_cycle} cycles · latest {u.latest.toFixed(2)}
            </span>
          </figure>
        );
      })}
    </div>
  );
}
