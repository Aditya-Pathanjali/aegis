import type { components } from "./schema";

type S = components["schemas"];
export type Health = S["HealthResponse"];
export type Dataset = S["DatasetResponse"];
export type Series = S["SeriesResponse"];
export type UnitSeries = S["UnitSeries"];
export type DocumentInfo = S["DocumentInfo"];
export type RunSummary = S["RunSummary"];
export type RunDetail = S["RunDetail"];
export type RunTotals = S["RunTotals"];
export type TraceEvent = S["TraceEvent"];
export type Claim = S["ClaimVerification"];
export type EvidenceItem = S["EvidenceItem"];
export type ChunkItem = S["ChunkItem"];
export type FinalReport = S["FinalReport"];
export type ApprovalAction = S["ApprovalAction"];
export type Evaluation = S["EvaluationResults"];
export type EvalSummary = S["EvalModeSummary"];
export type EvalRow = S["EvalRow"];

export const ACTIVE_STATUSES = new Set(["queued", "planning", "executing", "verifying", "retrying", "synthesizing", "pending"]);
export const FINAL_STATUSES = new Set(["completed", "failed", "rejected", "cancelled"]);

export class ApiError extends Error {
  constructor(
    readonly status: number,
    message: string,
  ) {
    super(message);
  }
}

/** FastAPI puts a string or a list of validation errors in `detail`; turn either into one sentence. */
function messageFrom(body: unknown, fallback: string): string {
  if (body && typeof body === "object" && "detail" in body) {
    const detail = (body as { detail: unknown }).detail;
    if (typeof detail === "string") return detail;
    if (Array.isArray(detail)) {
      return detail
        .map((d) => (d && typeof d === "object" && "msg" in d ? String((d as { msg: unknown }).msg) : String(d)))
        .join("; ");
    }
  }
  return fallback;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, { ...init, headers: { Accept: "application/json", ...(init?.headers ?? {}) } });
  } catch {
    throw new ApiError(0, "Can't reach the Aegis server. Is it running?");
  }
  const text = await res.text();
  const body: unknown = text ? safeJson(text) : null;
  if (!res.ok) throw new ApiError(res.status, messageFrom(body, `Request failed (${res.status}).`));
  return body as T;
}

function safeJson(text: string): unknown {
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
}

export const api = {
  health: () => request<Health>("/api/health"),
  dataset: () => request<Dataset>("/api/dataset"),
  series: (column: string, points = 40) =>
    request<Series>(`/api/dataset/series?column=${encodeURIComponent(column)}&points=${points}`),
  documents: () => request<DocumentInfo[]>("/api/documents"),
  /** The latest evaluation, or null when none has been run yet. */
  evaluation: () =>
    request<Evaluation>("/api/evaluation").catch((e: unknown) => {
      if (e instanceof ApiError && e.status === 404) return null;
      throw e;
    }),
  runs: (limit = 50) => request<RunSummary[]>(`/api/runs?limit=${limit}`),
  run: (id: string) => request<RunDetail>(`/api/runs/${encodeURIComponent(id)}`),
  createRun: (input: { query: string; requireApproval: boolean; verifyClaims: boolean; file?: File | null }) => {
    if (input.file) {
      const form = new FormData();
      form.set("query", input.query);
      form.set("require_approval", String(input.requireApproval));
      form.set("verify_claims", String(input.verifyClaims));
      form.set("file", input.file);
      return request<RunSummary>("/api/runs", { method: "POST", body: form });
    }
    return request<RunSummary>("/api/runs", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query: input.query,
        require_approval: input.requireApproval,
        verify_claims: input.verifyClaims,
      }),
    });
  },
  decide: (id: string, action: ApprovalAction, feedback?: string) =>
    request<RunSummary>(`/api/runs/${encodeURIComponent(id)}/decision`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ action, feedback: feedback?.trim() || null }),
    }),
  cancel: (id: string) =>
    request<RunSummary>(`/api/runs/${encodeURIComponent(id)}/cancel`, { method: "POST" }),
};
