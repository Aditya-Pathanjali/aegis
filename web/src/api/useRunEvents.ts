import { useEffect, useRef, useState } from "react";
import type { RunTotals, TraceEvent } from "./client";

export type StreamStatus = { status: string; error: string | null; totals: RunTotals | null };

/**
 * Live progress of one run over server-sent events. The server sends the history first and
 * then new events; events are de-duplicated by id, so a reconnect that replays the history
 * changes nothing. The stream closes itself when the server says the run has ended.
 */
export function useRunEvents(runId: string | undefined) {
  const [events, setEvents] = useState<TraceEvent[]>([]);
  const [status, setStatus] = useState<StreamStatus | null>(null);
  const [ended, setEnded] = useState(false);
  const seen = useRef(new Set<string>());

  useEffect(() => {
    if (!runId) return;
    seen.current = new Set();
    setEvents([]);
    setStatus(null);
    setEnded(false);

    const source = new EventSource(`/api/runs/${encodeURIComponent(runId)}/events`);
    let pending: TraceEvent[] = [];
    let frame = 0;
    const flush = () => {
      frame = 0;
      const batch = pending;
      pending = [];
      if (batch.length) setEvents((prev) => [...prev, ...batch]);
    };

    source.addEventListener("trace", (e) => {
      const ev = JSON.parse((e as MessageEvent<string>).data) as TraceEvent;
      if (seen.current.has(ev.event_id)) return;
      seen.current.add(ev.event_id);
      pending.push(ev);
      // Batch a burst (the history on connect) into one render.
      if (!frame) frame = requestAnimationFrame(flush);
    });
    source.addEventListener("status", (e) => {
      const data = JSON.parse((e as MessageEvent<string>).data) as {
        status: string;
        error?: string | null;
        totals?: RunTotals | null;
      };
      setStatus({ status: data.status, error: data.error ?? null, totals: data.totals ?? null });
    });
    source.addEventListener("end", () => {
      setEnded(true);
      source.close();
    });

    return () => {
      if (frame) cancelAnimationFrame(frame);
      source.close();
    };
  }, [runId]);

  return { events, status, ended };
}
