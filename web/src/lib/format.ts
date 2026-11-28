export function duration(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds)) return "–";
  if (seconds < 60) return `${seconds.toFixed(seconds < 10 ? 1 : 0)} s`;
  const m = Math.floor(seconds / 60);
  const s = Math.round(seconds % 60);
  return `${m} min ${s.toString().padStart(2, "0")} s`;
}

export function cost(usd: number | null | undefined): string {
  if (usd == null) return "cost unknown";
  if (usd === 0) return "$0.00";
  if (usd < 0.01) return `$${usd.toFixed(4)}`;
  return `$${usd.toFixed(2)}`;
}

export function count(n: number | null | undefined): string {
  return n == null ? "–" : n.toLocaleString("en-US");
}

export function when(iso: string | null | undefined): string {
  if (!iso) return "";
  const d = new Date(iso);
  const diff = (Date.now() - d.getTime()) / 1000;
  if (diff < 45) return "just now";
  if (diff < 3600) return `${Math.round(diff / 60)} min ago`;
  if (diff < 86400) return `${Math.round(diff / 3600)} h ago`;
  return d.toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" });
}

export function plural(n: number, one: string, many = `${one}s`): string {
  return `${n} ${n === 1 ? one : many}`;
}

export const STATUS_LABEL: Record<string, string> = {
  queued: "Queued",
  pending: "Queued",
  planning: "Planning",
  executing: "Working",
  verifying: "Verifying",
  retrying: "Re-analysing",
  synthesizing: "Writing",
  waiting_approval: "Waiting for review",
  completed: "Completed",
  failed: "Failed",
  rejected: "Rejected",
  cancelled: "Cancelled",
};

export const ROLE_LABEL: Record<string, string> = {
  planner: "Planner",
  data_analyst: "Data analyst",
  research: "Researcher",
  verification: "Verifier",
  synthesizer: "Writer",
};
