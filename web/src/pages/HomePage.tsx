import { ArrowRight, FileSpreadsheet, ShieldCheck, Upload, UserCheck, X } from "lucide-react";
import { motion } from "motion/react";
import { useId, useRef, useState, type KeyboardEvent, type ReactNode } from "react";
import { Link, useNavigate } from "react-router";
import { api } from "../api/client";
import { columnLabel, RiseChart } from "../components/Fleet";
import { Button, Card, cx, ErrorBanner, Eyebrow, Skeleton } from "../components/ui";
import { count } from "../lib/format";
import { useLoad } from "../lib/misc";

const EXAMPLES = [
  "Which engines should we inspect first, and why?",
  "Which engines show the strongest rise in Ps30 (sensor_11) over their history?",
  "Which sensors change the most as the engines wear?",
  "How many cycles has each engine run, and which have run longest?",
];

export function HomePage() {
  const health = useLoad(api.health);
  const dataset = useLoad(api.dataset);
  const series = useLoad(() => api.series("sensor_11"));
  const navigate = useNavigate();

  const [query, setQuery] = useState("");
  const [verify, setVerify] = useState(true);
  const [approval, setApproval] = useState(false);
  const [file, setFile] = useState<File | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const fileInput = useRef<HTMLInputElement>(null);
  const qid = useId();

  const ready = health.data?.llm_ready ?? false;
  const canSubmit = ready && query.trim().length >= 3 && !busy;

  async function submit() {
    if (!canSubmit) return;
    setBusy(true);
    setError(null);
    try {
      const run = await api.createRun({ query: query.trim(), verifyClaims: verify, requireApproval: approval, file });
      navigate(`/runs/${run.id}`);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      setBusy(false);
    }
  }

  function onKey(e: KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && (e.metaKey || e.ctrlKey)) {
      e.preventDefault();
      void submit();
    }
  }

  return (
    <div className="flex flex-col gap-6">
      <motion.div initial={{ opacity: 0, y: 8 }} animate={{ opacity: 1, y: 0 }} transition={{ duration: 0.45 }} className="flex flex-col gap-2">
        <h1 className="m-0 max-w-[22ch] font-display text-[clamp(30px,4.2vw,44px)] leading-[1.06] font-semibold tracking-[-0.02em] text-balance">
          Ask about the fleet. Every claim gets checked.
        </h1>
        <p className="m-0 max-w-[62ch] text-[15px] text-muted text-pretty">
          A planner splits your question, agents query the sensor data and the reference documents, and a verifier
          checks every claim against what they actually found before the answer is written.
        </p>
      </motion.div>

      {health.data && !health.data.llm_ready && (
        <ErrorBanner>
          <strong className="font-semibold">The language model isn't set up.</strong> {health.data.llm_problem} Add your key to{" "}
          <code className="font-mono">.env</code> and restart Aegis.
        </ErrorBanner>
      )}
      {health.error && <ErrorBanner>{health.error}</ErrorBanner>}

      <div className="flex flex-wrap items-start gap-6">
        <Card className="flex min-w-0 flex-[999_1_520px] flex-col gap-5 p-5 sm:p-6">
          <div className="flex flex-col gap-2">
            <label htmlFor={qid} className="font-display text-base font-semibold">
              Your question
            </label>
            <textarea
              id={qid}
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={onKey}
              rows={3}
              maxLength={2000}
              placeholder="Which engines should we inspect first, and why?"
              className="w-full resize-y rounded-[12px] border border-line bg-card-2 px-4 py-3 text-[16px] leading-relaxed text-ink placeholder:text-muted/70 transition-[border-color,box-shadow] focus:border-accent focus:shadow-[0_0_0_4px_var(--accent-soft)] focus:outline-none"
            />
            <div className="flex flex-wrap gap-2" aria-label="Example questions">
              {EXAMPLES.map((ex) => (
                <button
                  key={ex}
                  type="button"
                  onClick={() => setQuery(ex)}
                  className="min-h-9 rounded-full border border-line bg-card px-3 text-left text-[13px] text-ink transition-colors hover:border-accent hover:bg-accent-soft cursor-pointer"
                >
                  {ex}
                </button>
              ))}
            </div>
          </div>

          <div className="grid gap-3 sm:grid-cols-2">
            <Switch
              checked={verify}
              onChange={setVerify}
              icon={<ShieldCheck className="size-4" />}
              title="Check every claim"
              note={verify ? "Recommended. Claims the evidence doesn't back are left out." : "Off: claims go into the answer unchecked."}
            />
            <Switch
              checked={approval}
              onChange={setApproval}
              icon={<UserCheck className="size-4" />}
              title="Wait for my approval"
              note="The answer isn't final until you approve it. Runs also pause on their own when too few claims check out."
            />
          </div>

          <div className="flex flex-col gap-2">
            <Eyebrow>Data</Eyebrow>
            <div className="flex flex-wrap items-center gap-3 rounded-[12px] border border-dashed border-line bg-card-2 px-4 py-3">
              <FileSpreadsheet className="size-5 text-muted" aria-hidden />
              <div className="min-w-0 flex-1 text-[13.5px]">
                {file ? (
                  <>
                    <strong className="font-semibold">{file.name}</strong>{" "}
                    <span className="text-muted">· {count(Math.round(file.size / 1024))} KB · your CSV</span>
                  </>
                ) : dataset.data ? (
                  <>
                    <strong className="font-semibold">{dataset.data.name}</strong>{" "}
                    <span className="text-muted">
                      · {count(dataset.data.units?.length ?? 0)} engines · {count(dataset.data.row_count)} rows · NASA C-MAPSS
                    </span>
                  </>
                ) : (
                  <span className="text-muted">Loading the sample dataset…</span>
                )}
              </div>
              <input
                ref={fileInput}
                type="file"
                accept=".csv,text/csv"
                className="sr-only"
                aria-label="Upload a CSV file"
                onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              />
              {file ? (
                <Button size="sm" variant="ghost" icon={<X className="size-4" />} onClick={() => { setFile(null); if (fileInput.current) fileInput.current.value = ""; }}>
                  Use the sample
                </Button>
              ) : (
                <Button size="sm" icon={<Upload className="size-4" />} onClick={() => fileInput.current?.click()}>
                  Use my own CSV
                </Button>
              )}
            </div>
          </div>

          {error && <ErrorBanner>{error}</ErrorBanner>}

          <div className="flex flex-wrap items-center justify-between gap-3">
            <span className="text-[12.5px] text-muted">
              {health.data?.model ? (
                <>
                  Model <span className="font-mono">{health.data.model}</span> · Ctrl+Enter to run
                </>
              ) : (
                "Ctrl+Enter to run"
              )}
            </span>
            <Button variant="primary" busy={busy} disabled={!canSubmit} onClick={() => void submit()} icon={<ArrowRight className="size-4" />}>
              Run analysis
            </Button>
          </div>
        </Card>

        <Card className="flex min-w-0 flex-[1_1_320px] flex-col gap-4 p-5">
          <div className="flex flex-col gap-1">
            <h2 className="m-0 font-display text-base font-semibold">The fleet right now</h2>
            <p className="m-0 text-[12.5px] text-muted">
              Rise in {columnLabel("sensor_11")} from each engine's first cycles to its latest. Computed from the data, not by
              the model.
            </p>
          </div>
          {series.data ? (
            <RiseChart series={series.data} />
          ) : series.error ? (
            <p className="text-[13px] text-muted">{series.error}</p>
          ) : (
            <Skeleton className="h-[420px]" />
          )}
          <Link to="/fleet" className="inline-flex items-center gap-1.5 text-[13px] font-medium text-accent no-underline hover:text-accent-strong">
            Every engine's history <ArrowRight className="size-3.5" aria-hidden />
          </Link>
        </Card>
      </div>
    </div>
  );
}

function Switch({ checked, onChange, icon, title, note }: { checked: boolean; onChange: (v: boolean) => void; icon: ReactNode; title: string; note: string }) {
  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      onClick={() => onChange(!checked)}
      className={cx(
        "flex min-h-11 items-start gap-3 rounded-[12px] border px-3.5 py-3 text-left transition-[background-color,border-color] cursor-pointer",
        checked ? "border-accent/60 bg-accent-soft/50" : "border-line bg-card hover:bg-card-2",
      )}
    >
      <span className={cx("relative mt-0.5 inline-flex h-5 w-9 shrink-0 rounded-full transition-colors", checked ? "bg-accent" : "bg-thread")}>
        <motion.span
          className="absolute top-0.5 left-0.5 size-4 rounded-full bg-card shadow"
          animate={{ x: checked ? 16 : 0 }}
          transition={{ type: "spring", stiffness: 500, damping: 32 }}
        />
      </span>
      <span className="flex min-w-0 flex-col gap-0.5">
        <span className="flex items-center gap-1.5 text-sm font-semibold text-ink">
          {icon}
          {title}
        </span>
        <span className="text-[12.5px] text-muted">{note}</span>
      </span>
    </button>
  );
}
