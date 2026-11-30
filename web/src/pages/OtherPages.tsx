import { ExternalLink, FileText } from "lucide-react";
import { motion } from "motion/react";
import { useId, useState } from "react";
import { Link } from "react-router";
import { api } from "../api/client";
import { columnLabel, FleetGrid, RiseChart } from "../components/Fleet";
import { Card, cx, ErrorBanner, Eyebrow, Skeleton } from "../components/ui";
import { count } from "../lib/format";
import { useLoad } from "../lib/misc";

export function FleetPage() {
  const dataset = useLoad(api.dataset);
  const [column, setColumn] = useState("sensor_11");
  const series = useLoad(() => api.series(column, 48), column);
  const [order, setOrder] = useState<"trend" | "number">("trend");
  const sid = useId();
  const columns = dataset.data?.varying_columns?.filter((c) => c.startsWith("sensor_")) ?? [];

  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-col gap-1">
        <h1 className="m-0 font-display text-[clamp(26px,3.2vw,34px)] font-semibold tracking-[-0.015em]">The fleet</h1>
        <p className="m-0 max-w-[70ch] text-muted text-pretty">
          {dataset.data
            ? `${dataset.data.name}: ${count(dataset.data.units?.length ?? 0)} engines, ${count(dataset.data.row_count)} operating cycles. ${dataset.data.description}`
            : "Loading the dataset…"}
        </p>
      </div>
      {dataset.error && <ErrorBanner>{dataset.error}</ErrorBanner>}

      <Card className="flex flex-col gap-4 p-5 sm:p-6">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div className="flex flex-col gap-1.5">
            <label htmlFor={sid} className="font-display text-base font-semibold">
              Sensor
            </label>
            <select
              id={sid}
              value={column}
              onChange={(e) => setColumn(e.target.value)}
              className="min-h-10 rounded-[10px] border border-line bg-card px-3 text-sm text-ink focus:border-accent focus:outline-none"
            >
              {(columns.length ? columns : ["sensor_11"]).map((c) => (
                <option key={c} value={c}>
                  {columnLabel(c)}
                </option>
              ))}
            </select>
          </div>
          <div role="radiogroup" aria-label="Order" className="flex gap-1 rounded-[10px] border border-line bg-card-2 p-1">
            {(["trend", "number"] as const).map((o) => (
              <button
                key={o}
                type="button"
                role="radio"
                aria-checked={order === o}
                onClick={() => setOrder(o)}
                className={cx("min-h-9 rounded-[7px] px-3 text-[13px] font-medium transition-colors cursor-pointer", order === o ? "bg-card text-ink shadow-sm" : "text-muted hover:text-ink")}
              >
                {o === "trend" ? "Biggest change first" : "By engine number"}
              </button>
            ))}
          </div>
        </div>
        <p className="m-0 text-[12.5px] text-muted">
          Smoothed over 9 cycles. Every chart shares the same scales, and each history ends at the engine's latest cycle. The figure top right is the
          change from its first cycles to its latest. Only columns that vary are listed.
        </p>
        {series.data ? (
          <motion.div key={column} initial={{ opacity: 0 }} animate={{ opacity: 1 }}>
            <FleetGrid series={series.data} sortByTrend={order === "trend"} />
          </motion.div>
        ) : series.error ? (
          <ErrorBanner>{series.error}</ErrorBanner>
        ) : (
          <Skeleton className="h-[420px]" />
        )}
      </Card>

      {series.data && (
        <Card className="flex flex-col gap-3 p-5 sm:p-6">
          <h2 className="m-0 font-display text-base font-semibold">Change in {columnLabel(column)} by engine</h2>
          <RiseChart series={series.data} />
        </Card>
      )}
    </div>
  );
}

export function DocumentsPage() {
  const docs = useLoad(api.documents);
  return (
    <div className="flex flex-col gap-5">
      <div className="flex flex-col gap-1">
        <h1 className="m-0 font-display text-[clamp(26px,3.2vw,34px)] font-semibold tracking-[-0.015em]">Reference documents</h1>
        <p className="m-0 max-w-[70ch] text-muted text-pretty">
          The researcher searches these passages. Every claim it makes must quote one of them word for word to pass the verifier.
        </p>
      </div>
      {docs.error && <ErrorBanner>{docs.error}</ErrorBanner>}
      {!docs.data && !docs.error && <Skeleton className="h-60" />}
      <ul className="m-0 grid list-none grid-cols-[repeat(auto-fill,minmax(min(320px,100%),1fr))] gap-3 p-0">
        {docs.data?.map((d, i) => {
          const url = /^https?:\/\//.test(d.source) ? d.source : null;
          return (
            <motion.li key={d.doc_id} initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ delay: i * 0.05 }}>
              <Card className="flex h-full flex-col gap-3 p-5">
                <FileText className="size-5 text-accent" aria-hidden />
                <h2 className="m-0 font-display text-[16px] leading-snug font-semibold">{d.title}</h2>
                <div className="mt-auto flex flex-wrap items-center gap-x-3 gap-y-1 font-mono text-[11.5px] text-muted">
                  <span>{d.chunk_count} passages</span>
                  {url ? (
                    <a href={url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-1 text-accent">
                      original <ExternalLink className="size-3" aria-hidden />
                    </a>
                  ) : (
                    <span>{d.source}</span>
                  )}
                </div>
              </Card>
            </motion.li>
          );
        })}
      </ul>
      {docs.data?.length === 0 && <p className="text-muted">No documents are loaded. Put Markdown files in corpus/ and restart Aegis.</p>}
    </div>
  );
}

export function NotFoundPage() {
  return (
    <Card className="flex flex-col items-start gap-3 p-6">
      <Eyebrow>404</Eyebrow>
      <h1 className="m-0 font-display text-xl font-semibold">Nothing here</h1>
      <Link to="/" className="text-accent">Back to asking questions</Link>
    </Card>
  );
}
