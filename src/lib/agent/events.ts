/**
 * Wire protocol for `POST /api/agent`: newline-delimited JSON (`application/x-ndjson`).
 * Shared by the route, the browser client and the eval harness — keep it free of
 * server-only imports.
 *
 *   {"type":"step", "step": AgentStep}         one per graph node as it finishes
 *   {"type":"context", "results": [...]}       the chunks the answer will cite, [Source N] order
 *   {"type":"delta", "text": "..."}            answer text, streamed
 *   {"type":"done", "model": "...", ...}       last line on success
 *   {"type":"error", "message": "..."}         last line instead of `done` on a failure after headers
 *                                              were sent, including a provider failing mid-answer
 *                                              (earlier deltas stand, but the answer is incomplete)
 */

import type { AgentStep } from "@/lib/agent/graph";
import type { RetrievalResult } from "@/lib/retrievalResult";

export type AgentEvent =
  | { type: "step"; step: AgentStep }
  | { type: "context"; results: RetrievalResult[] }
  | { type: "delta"; text: string }
  | { type: "done"; model: string; rounds: number; llmCalls: number; ms: number }
  | { type: "error"; message: string };

export function encodeEvent(e: AgentEvent): string {
  return JSON.stringify(e) + "\n";
}

/**
 * Incremental NDJSON decoder: feed it arbitrary byte-chunk boundaries, get whole events.
 * Malformed lines are skipped (a proxy could inject keep-alive noise).
 */
export function createEventDecoder(onEvent: (e: AgentEvent) => void) {
  let buf = "";
  const emit = (line: string) => {
    const t = line.trim();
    if (!t) return;
    try {
      const e = JSON.parse(t) as AgentEvent;
      if (e && typeof e === "object" && typeof (e as { type?: unknown }).type === "string") onEvent(e);
    } catch {
      /* skip malformed line */
    }
  };
  return {
    push(text: string) {
      buf += text;
      let nl: number;
      while ((nl = buf.indexOf("\n")) >= 0) {
        emit(buf.slice(0, nl));
        buf = buf.slice(nl + 1);
      }
    },
    end() {
      emit(buf);
      buf = "";
    },
  };
}

/** Human-readable one-liner for a step (UI trace + eval logs). */
export function describeStep(s: AgentStep): string {
  switch (s.node) {
    case "plan":
      return s.queries.length > 1
        ? `Planned ${s.queries.length} searches: ${s.queries.map((q) => `"${q}"`).join(", ")}`
        : `Planned a single search${s.fallback ? " (planner unavailable)" : ""}`;
    case "retrieve":
      return `Round ${s.round}: ${s.found} hits, ${s.added} new chunk${s.added === 1 ? "" : "s"}` +
        (s.failed ? ` (${s.failed} search${s.failed === 1 ? "" : "es"} failed)` : "");
    case "grade":
      if (s.unchanged) return "Follow-up search found nothing new: answering with what was found";
      if (s.fallback) return "Grader unavailable: using top-ranked chunks";
      if (!s.graded) return "Nothing retrieved to grade";
      return `Graded ${s.relevant}/${s.graded} relevant: ` +
        (s.sufficient ? "enough to answer" : s.followUpQuery ? `missing info (follow-up: "${s.followUpQuery}")` : "not enough, answering with what was found");
  }
}
