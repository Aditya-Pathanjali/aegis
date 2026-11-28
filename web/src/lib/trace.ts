import type { ChunkItem, Claim, EvidenceItem, RunDetail } from "../api/client";

export type SourceKind = "sql" | "describe" | "doc" | "tool";
export type ClaimState = "verified" | "rejected" | "contradicted" | "unchecked";

export type SourceNode = {
  id: string;
  kind: SourceKind;
  title: string;
  meta: string;
  preview: string;
  evidence?: EvidenceItem;
  chunk?: ChunkItem;
  claimIdx: number[];
};

export type ClaimNode = {
  index: number;
  text: string;
  state: ClaimState;
  sourceIds: string[];
  answerIds: string[];
  quote: string | null;
  notes: string;
  numericMismatch: boolean;
};

export type AnswerNode = {
  id: string;
  kind: "answer" | "action" | "conclusion";
  label: string;
  text: string;
  claimIdx: number[];
};

export type Trace = {
  sources: SourceNode[];
  claims: ClaimNode[];
  answer: AnswerNode[];
  verificationSkipped: boolean;
};

type SqlOutput = { columns?: string[]; row_count?: number; rows?: unknown[][]; truncated?: boolean };

export function sqlOutput(e: EvidenceItem | undefined): SqlOutput | null {
  const out = e?.output;
  if (!out || typeof out !== "object" || Array.isArray(out)) return null;
  return out as SqlOutput;
}

export function sqlText(e: EvidenceItem | undefined): string {
  const args = e?.arguments ?? {};
  const sql = args["sql"] ?? args["query"];
  return typeof sql === "string" ? sql : "";
}

function oneLine(s: string, max = 96): string {
  const flat = s.replace(/\s+/g, " ").trim();
  return flat.length > max ? `${flat.slice(0, max - 1)}…` : flat;
}

function describeSource(id: string, detail: RunDetail): Omit<SourceNode, "claimIdx"> | null {
  const e = detail.evidence?.[id];
  if (e) {
    if (e.tool_name === "sql_query") {
      const out = sqlOutput(e);
      const cols = out?.columns ?? [];
      const title = cols.length ? cols.slice(0, 3).join(", ") + (cols.length > 3 ? ", …" : "") : "SQL query";
      const rows = out?.row_count ?? 0;
      return {
        id, kind: "sql", evidence: e, title,
        meta: `SQL · ${rows} row${rows === 1 ? "" : "s"}${out?.truncated ? ", cut short" : ""}`,
        preview: oneLine(sqlText(e)),
      };
    }
    if (e.tool_name === "describe_dataset") {
      const out = sqlOutput(e);
      return { id, kind: "describe", evidence: e, title: "Dataset description", meta: `${out?.columns?.length ?? 0} columns`, preview: "Columns, types, null counts and statistics" };
    }
    return { id, kind: "tool", evidence: e, title: e.tool_name, meta: "tool call", preview: oneLine(JSON.stringify(e.arguments ?? {})) };
  }
  const chunk = detail.chunks?.[id];
  if (chunk) {
    const n = /_chunk_(\d+)$/.exec(chunk.chunk_id);
    return {
      id, kind: "doc", chunk, title: chunk.title || chunk.chunk_id,
      meta: n ? `document · passage ${Number(n[1]) + 1}` : "document",
      preview: oneLine(chunk.content),
    };
  }
  return null;
}

function claimState(c: Claim): ClaimState {
  if (c.status === "supported") return "verified";
  if (c.status === "contradicted") return "contradicted";
  return "rejected";
}

/** Sources → claims → answer, all taken from the run: nothing here is inferred by the UI. */
export function buildTrace(detail: RunDetail): Trace {
  const verificationSkipped = detail.verification?.status === "skipped";
  const findings = detail.findings ?? [];
  const known = (id: string) => Boolean(detail.evidence?.[id] || detail.chunks?.[id]);

  let claims: ClaimNode[];
  if (verificationSkipped) {
    claims = findings.map((f, index) => ({
      index, text: f.statement, state: "unchecked" as const,
      sourceIds: (f.evidence ?? []).map((r) => r.ref_id).filter(known),
      answerIds: [], quote: null, notes: "Verification was turned off for this run.", numericMismatch: false,
    }));
  } else {
    const refsByStatement = new Map(findings.map((f) => [f.statement.trim(), (f.evidence ?? []).map((r) => r.ref_id)]));
    claims = (detail.verification?.claims ?? []).map((c, index) => {
      let ids = (c.evidence_sources ?? []).filter(known);
      if (!ids.length) ids = (refsByStatement.get(c.claim.trim()) ?? []).filter(known);
      return {
        index, text: c.claim, state: claimState(c), sourceIds: Array.from(new Set(ids)), answerIds: [],
        quote: c.quote_span ?? null, notes: c.notes ?? "", numericMismatch: c.numeric_mismatch,
      };
    });
  }

  const sources: SourceNode[] = [];
  const byId = new Map<string, SourceNode>();
  claims.forEach((c) => {
    c.sourceIds.forEach((id) => {
      let node = byId.get(id);
      if (!node) {
        const base = describeSource(id, detail);
        if (!base) return;
        node = { ...base, claimIdx: [] };
        byId.set(id, node);
        sources.push(node);
      }
      node.claimIdx.push(c.index);
    });
  });

  const answer: AnswerNode[] = [];
  const report = detail.report;
  const cit = report?.citations;
  const fits = cit && (cit.refers_to === "findings") === verificationSkipped;
  if (report) {
    const s = report.executive_summary;
    answer.push({ id: "answer", kind: "answer", label: "Answer", text: s.final_finding, claimIdx: fits ? (cit.final_finding ?? []) : [] });
    (s.actionable_recommendations ?? []).forEach((text, i) =>
      answer.push({ id: `action-${i}`, kind: "action", label: `Action ${i + 1}`, text, claimIdx: fits ? (cit.actionable_recommendations?.[i] ?? []) : [] }),
    );
    (s.key_conclusions ?? []).forEach((text, i) =>
      answer.push({ id: `conclusion-${i}`, kind: "conclusion", label: `Conclusion ${i + 1}`, text, claimIdx: fits ? (cit.key_conclusions?.[i] ?? []) : [] }),
    );
  }
  answer.forEach((a) => {
    a.claimIdx = a.claimIdx.filter((i) => i >= 0 && i < claims.length);
    a.claimIdx.forEach((i) => claims[i]?.answerIds.push(a.id));
  });

  return { sources, claims, answer, verificationSkipped };
}

/** The claim to show first: the first one the answer cites, else the first verified one. */
export function defaultClaim(trace: Trace): number {
  const cited = trace.answer.find((a) => a.claimIdx.length)?.claimIdx[0];
  if (cited != null) return cited;
  const ok = trace.claims.find((c) => c.state === "verified");
  return ok ? ok.index : 0;
}
