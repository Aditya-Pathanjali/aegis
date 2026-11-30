import { Moon, Plus, Sun } from "lucide-react";
import { MotionConfig } from "motion/react";
import { useEffect, useState } from "react";
import { Link, NavLink, Outlet, useLocation, useNavigate } from "react-router";
import { api, type RunSummary } from "../api/client";
import { duration, when } from "../lib/format";
import { useTheme } from "../lib/misc";
import { Button, cx, Logo, StatusPill } from "./ui";

const NAV = [
  { to: "/", label: "Ask", end: true },
  { to: "/fleet", label: "Fleet", end: false },
  { to: "/documents", label: "Documents", end: false },
  { to: "/results", label: "Results", end: false },
];

export function Shell() {
  const [theme, toggleTheme] = useTheme();
  return (
    <MotionConfig reducedMotion="user">
      <a href="#main" className="sr-only focus:not-sr-only focus:fixed focus:left-4 focus:top-3 focus:z-50 focus:rounded-lg focus:bg-card focus:px-3 focus:py-2">
        Skip to content
      </a>
      <header className="z-30 border-b border-line bg-card/85 backdrop-blur-md sm:sticky sm:top-0">
        <div className="mx-auto flex max-w-[1520px] flex-wrap items-center justify-between gap-3 px-5 py-3 sm:px-7">
          <Link to="/" className="flex items-center gap-2.5 rounded-lg text-ink no-underline">
            <Logo className="size-7" />
            <span className="font-display text-xl font-bold tracking-tight">aegis</span>
            <span className="hidden text-[13px] text-muted md:inline">maintenance analyst that checks its own claims</span>
          </Link>
          <div className="flex items-center gap-1">
            <nav aria-label="Main" className="flex items-center gap-1">
              {NAV.map((n) => (
                <NavLink
                  key={n.to}
                  to={n.to}
                  end={n.end}
                  className={({ isActive }) =>
                    cx(
                      "inline-flex min-h-10 items-center rounded-[9px] px-3 text-sm font-medium no-underline transition-colors",
                      isActive ? "bg-ink text-paper" : "text-ink hover:bg-card-2",
                    )
                  }
                >
                  {n.label}
                </NavLink>
              ))}
            </nav>
            <button
              type="button"
              onClick={toggleTheme}
              aria-label={theme === "dark" ? "Switch to light theme" : "Switch to dark theme"}
              className="ml-1 inline-flex size-10 items-center justify-center rounded-[9px] text-ink transition-colors hover:bg-card-2 cursor-pointer"
            >
              {theme === "dark" ? <Sun className="size-[18px]" /> : <Moon className="size-[18px]" />}
            </button>
          </div>
        </div>
      </header>
      <div className="mx-auto flex max-w-[1520px] flex-col gap-6 px-5 pt-6 pb-16 sm:px-7 lg:flex-row">
        <RunsRail />
        <main id="main" className="min-w-0 flex-1">
          <Outlet />
        </main>
      </div>
    </MotionConfig>
  );
}

function RunsRail() {
  const [runs, setRuns] = useState<RunSummary[] | null>(null);
  const location = useLocation();
  const navigate = useNavigate();

  useEffect(() => {
    let alive = true;
    const load = () => api.runs(30).then((r) => alive && setRuns(r)).catch(() => alive && setRuns((x) => x ?? []));
    load();
    const t = window.setInterval(() => document.visibilityState === "visible" && load(), 4000);
    return () => {
      alive = false;
      window.clearInterval(t);
    };
  }, [location.pathname]);

  return (
    <aside aria-label="Runs" className="flex w-full min-w-0 flex-col gap-3 lg:w-[272px] lg:shrink-0">
      <div className="flex items-center justify-between gap-3 lg:flex-col lg:items-stretch">
        <h2 className="m-0 font-mono text-[11.5px] tracking-[0.08em] text-muted uppercase lg:order-2 lg:mt-2">Recent runs</h2>
        <Button variant="primary" size="sm" className="lg:order-1 lg:min-h-11 lg:text-sm" icon={<Plus className="size-4" />} onClick={() => navigate("/")}>
          New question
        </Button>
      </div>
      {runs === null ? (
        <div className="flex gap-2 lg:flex-col">
          {[0, 1, 2].map((i) => (
            <div key={i} className="h-[72px] w-[240px] shrink-0 animate-pulse rounded-xl bg-line-soft lg:w-auto" />
          ))}
        </div>
      ) : runs.length === 0 ? (
        <p className="text-[13px] text-muted">No runs yet. Ask a question to start one.</p>
      ) : (
        <ol className="-mx-1 flex snap-x gap-2 overflow-x-auto px-1 pb-1 lg:mx-0 lg:flex-col lg:overflow-visible lg:px-0">
          {runs.map((r) => (
            <li key={r.id} className="w-[250px] shrink-0 snap-start lg:w-auto">
              <NavLink
                to={`/runs/${r.id}`}
                className={({ isActive }) =>
                  cx(
                    "flex flex-col gap-1.5 rounded-xl border px-3 py-2.5 no-underline transition-[background-color,border-color]",
                    isActive ? "border-accent bg-card shadow-[0_0_0_3px_var(--accent-soft)]" : "border-line bg-card/70 hover:bg-card",
                  )
                }
              >
                <span className="line-clamp-2 text-[13.5px] font-semibold text-ink">{r.title || r.query}</span>
                <span className="flex flex-wrap items-center gap-2">
                  <StatusPill status={r.status} />
                  <span className="font-mono text-[11px] text-muted">
                    {when(r.created_at)}
                    {r.totals?.duration_s ? ` · ${duration(r.totals.duration_s)}` : ""}
                  </span>
                </span>
              </NavLink>
            </li>
          ))}
        </ol>
      )}
    </aside>
  );
}
