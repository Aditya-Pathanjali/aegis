import run from "../../e2e/fixtures/run.json";
import type { RunDetail } from "../api/client";
import { enginesIn } from "./misc";
import { cellMatches, claimNumbers } from "./numbers";
import { deriveProgress } from "./progress";
import { buildTrace, defaultClaim } from "./trace";

const detail = run as unknown as RunDetail;

describe("claimNumbers / cellMatches", () => {
  it("reads thousands separators and ignores numbers inside identifiers", () => {
    expect(claimNumbers("A total of 2,435 rows; sensor_11 rose by 0.56").map((n) => n.value)).toEqual([2435, 0.56]);
  });
  it("matches a result cell at the claim's precision only", () => {
    const nums = claimNumbers("mean sensor_4 of 1410.07");
    expect(cellMatches(1410.0667469879518, nums)).toBe(true);
    expect(cellMatches(1409.1354347826089, nums)).toBe(false);
    expect(cellMatches("1410.07", nums)).toBe(false);
  });
});

describe("enginesIn", () => {
  it("finds engine numbers in common phrasings", () => {
    expect(enginesIn("Engine unit 20 and engine unit 12 should be inspected")).toEqual([20, 12]);
    expect(enginesIn("Engine units 11, 14, and 3 demonstrate")).toEqual([11, 14, 3]);
    expect(enginesIn("from cycle 31 (unit 1) to cycle 217 (unit 12)")).toEqual([1, 12]);
    expect(enginesIn("unit 99 and unit 2", new Set([2]))).toEqual([2]);
  });
});

describe("buildTrace on a real run", () => {
  const trace = buildTrace(detail);

  it("has one claim per verified or rejected statement", () => {
    expect(trace.claims).toHaveLength(detail.verification?.claims?.length ?? -1);
    expect(trace.claims.filter((c) => c.state === "verified")).toHaveLength(5);
    expect(trace.claims.filter((c) => c.state === "rejected")).toHaveLength(2);
  });

  it("links only to sources that exist in the run", () => {
    const ids = new Set(trace.sources.map((s) => s.id));
    for (const c of trace.claims) for (const id of c.sourceIds) expect(ids.has(id)).toBe(true);
    for (const s of trace.sources) expect(Boolean(detail.evidence?.[s.id] || detail.chunks?.[s.id])).toBe(true);
  });

  it("follows the writer's citations into the answer, and never from a rejected claim", () => {
    const head = trace.answer.find((a) => a.kind === "answer");
    expect(head?.claimIdx).toEqual(detail.report?.citations?.final_finding);
    for (const c of trace.claims) {
      if (c.state === "rejected") expect(c.answerIds).toEqual([]);
    }
    expect(trace.answer.filter((a) => a.kind === "action")).toHaveLength(detail.report?.executive_summary.actionable_recommendations?.length ?? -1);
  });

  it("opens on a claim the answer cites", () => {
    expect(head(trace)).toContain(defaultClaim(trace));
  });
});

function head(trace: ReturnType<typeof buildTrace>): number[] {
  return trace.answer.find((a) => a.kind === "answer")?.claimIdx ?? [];
}

describe("deriveProgress on a real run", () => {
  it("shows every step done and the review waiting", () => {
    const p = deriveProgress(detail.events ?? [], detail.status);
    expect(p.planner).toBe("done");
    expect(p.subtasks.length).toBeGreaterThan(0);
    expect(p.subtasks.every((s) => s.state === "done")).toBe(true);
    expect(p.verifier).toBe("done");
    expect(p.verifierNote).toMatch(/^Kept 5 of 7 claims$/);
    expect(p.writer).toBe("done");
    expect(p.review).toBe("active");
    const sql = p.subtasks.flatMap((s) => s.tools).filter((t) => t.tool === "sql_query");
    expect(sql.length).toBeGreaterThan(0);
    expect(sql.every((t) => t.sql && t.rows != null)).toBe(true);
  });

  it("marks the active step as stopped when a run fails", () => {
    const events = (detail.events ?? []).filter((e) => e.agent_role !== "verification" && e.agent_role !== "synthesizer" && e.event_type !== "human_gate");
    const withStart = [...events, { ...events[0]!, event_id: "x", event_type: "agent_start", agent_role: "verification" as const }];
    expect(deriveProgress(withStart, "failed").verifier).toBe("failed");
  });
});
