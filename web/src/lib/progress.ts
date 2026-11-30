import type { TraceEvent } from "../api/client";

export type StepState = "pending" | "active" | "done" | "skipped" | "failed";

export type ToolCallView = {
  id: string;
  tool: string;
  ok: boolean;
  error: string | null;
  sql: string | null;
  query: string | null;
  rows: number | null;
  truncated: boolean;
  passages: number | null;
  ms: number;
};

export type SubtaskView = {
  id: string;
  title: string;
  role: string;
  state: StepState;
  tools: ToolCallView[];
  findings: number | null;
};

export type Progress = {
  cycle: number;
  planner: StepState;
  subtasks: SubtaskView[];
  verifier: StepState;
  verifierNote: string;
  writer: StepState;
  review: StepState;
  startedAt: string | null;
};

const str = (v: unknown): string | null => (typeof v === "string" ? v : null);
const num = (v: unknown): number | null => (typeof v === "number" && Number.isFinite(v) ? v : null);

/** What the workflow is doing, read from its trace events (only the latest planning cycle). */
export function deriveProgress(events: TraceEvent[], runStatus: string | undefined): Progress {
  let start = 0;
  let cycle = 0;
  events.forEach((e, i) => {
    if (e.event_type === "agent_start" && e.agent_role === "planner") {
      start = i;
      cycle += 1;
    }
  });
  const cur = events.slice(start);
  const startedAt = events.find((e) => e.event_type === "run_started")?.timestamp ?? events[0]?.timestamp ?? null;

  const p: Progress = { cycle, planner: "pending", subtasks: [], verifier: "pending", verifierNote: "", writer: "pending", review: "pending", startedAt };
  const byId = new Map<string, SubtaskView>();

  for (const e of cur) {
    const d = e.details ?? {};
    const role = e.agent_role ?? null;
    if (role === "planner") {
      if (e.event_type === "agent_start") p.planner = "active";
      if (e.event_type === "agent_finish") {
        p.planner = "done";
        const list = Array.isArray(d["subtasks"]) ? (d["subtasks"] as Record<string, unknown>[]) : [];
        p.subtasks = list.map((s) => ({
          id: str(s["id"]) ?? "", title: str(s["title"]) ?? "", role: str(s["role"]) ?? "",
          state: "pending" as StepState, tools: [], findings: null,
        }));
        p.subtasks.forEach((s) => byId.set(s.id, s));
      }
    } else if (role === "data_analyst" || role === "research") {
      const sub = byId.get(str(d["subtask_id"]) ?? "");
      if (!sub) continue;
      if (e.event_type === "agent_start") sub.state = "active";
      if (e.event_type === "agent_finish") {
        sub.state = "done";
        sub.findings = num(d["findings_count"]);
      }
      if (e.event_type === "tool_call") {
        const args = (d["arguments"] ?? {}) as Record<string, unknown>;
        sub.tools.push({
          id: e.event_id,
          tool: str(d["tool_name"]) ?? "tool",
          ok: d["success"] !== false,
          error: str(d["error"]),
          sql: str(args["sql"]) ?? str(args["query"] && d["tool_name"] === "sql_query" ? args["query"] : null),
          query: d["tool_name"] === "rag_search" ? str(args["query"]) : null,
          rows: num(d["row_count"]),
          truncated: d["truncated"] === true,
          passages: num(d["evidence_count"]),
          ms: e.duration_ms ?? 0,
        });
      }
    } else if (role === "verification") {
      if (e.event_type === "agent_start") p.verifier = "active";
      if (e.event_type === "verify") {
        if (d["skipped"] === true) {
          p.verifier = "skipped";
          p.verifierNote = "Turned off for this run";
        } else {
          p.verifier = "done";
          const kept = num(d["supported"]) ?? 0;
          const total = kept + (num(d["contradicted"]) ?? 0) + (num(d["unsupported"]) ?? 0) + (num(d["no_evidence"]) ?? 0);
          p.verifierNote = `Kept ${kept} of ${total} claim${total === 1 ? "" : "s"}`;
        }
      }
    } else if (role === "synthesizer") {
      if (e.event_type === "agent_start") p.writer = "active";
      if (e.event_type === "agent_finish") p.writer = "done";
    } else if (e.event_type === "human_gate") {
      p.review = "active";
    } else if (e.event_type === "human_gate_resume") {
      p.review = "done";
    }
  }

  if (p.writer === "done" && p.review === "pending" && runStatus === "completed") p.review = "skipped";
  if (runStatus === "failed" || runStatus === "cancelled") {
    const mark = (s: StepState): StepState => (s === "active" ? "failed" : s);
    p.planner = mark(p.planner);
    p.subtasks.forEach((s) => (s.state = mark(s.state)));
    p.verifier = mark(p.verifier);
    p.writer = mark(p.writer);
  }
  return p;
}
