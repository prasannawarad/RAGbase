/**
 * Plan/grade prompts and fail-open parsers for the corrective-RAG agent (`src/lib/agent/graph.ts`).
 * The answer prompt is shared with /api/chat: `src/lib/llmSecurity/answer.ts`.
 *
 * Pure functions only — no LLM, network or DB — so every branch is unit-testable.
 * Every parser returns a safe default on malformed model output: the agent must degrade to
 * plain one-shot RAG, never fail the request, when the model ignores the JSON contract.
 */

import { isolatedPrompt, oneLine, type LlmPrompt } from "@/lib/llmSecurity/prompt";
import type { RetrievalResult } from "@/lib/retrievalResult";

/** Hard caps that bound worst-case token spend per question (free-tier budgets). */
export const AGENT_LIMITS = {
  /** Total search queries per round, including the original question. */
  maxQueries: 3,
  /** Retrieve → grade cycles. Round 2 runs only if the grader asks for a follow-up search. */
  maxRounds: 2,
  /** Chunks shown to the grader (previews only). */
  maxGradeChunks: 12,
  gradePreviewChars: 400,
  /** Default chunks passed to the answer prompt; callers pass topK so A/B evals compare equal budgets. */
  maxContextChunks: 5,
  /** Used when the grader marks nothing relevant: give the answerer a little to refuse from. */
  fallbackContextChunks: 3,
  maxQueryChars: 300,
} as const;

function stripFences(raw: string): string {
  return raw.replace(/```json|```/g, "").trim();
}

/** Pull the first {...} object out of a model reply (models often add prose around JSON). */
function parseJsonObject(raw: string): Record<string, unknown> | null {
  const cleaned = stripFences(raw);
  const start = cleaned.indexOf("{");
  const end = cleaned.lastIndexOf("}");
  if (start < 0 || end <= start) return null;
  try {
    const v = JSON.parse(cleaned.slice(start, end + 1)) as unknown;
    return v && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : null;
  } catch {
    return null;
  }
}

function normalizeQuery(q: string): string {
  return q.replace(/\s+/g, " ").trim().slice(0, AGENT_LIMITS.maxQueryChars);
}

/** Case-insensitive de-dup that keeps first occurrence order. */
export function uniqueQueries(queries: string[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const raw of queries) {
    const q = normalizeQuery(raw);
    const key = q.toLowerCase();
    if (!q || seen.has(key)) continue;
    seen.add(key);
    out.push(q);
  }
  return out;
}

// ---------------------------------------------------------------- plan

const PLAN_INSTRUCTIONS = `You plan searches over a private document collection.

If answering the user's question needs facts about more than one entity, document, step or time period, list up to 2 short, self-contained search queries — one per missing fact. Otherwise return an empty list. Do not answer the question.

Respond ONLY with JSON: {"sub_queries": ["...", "..."]}`;

export function buildPlanPrompt(question: string): LlmPrompt {
  return isolatedPrompt(PLAN_INSTRUCTIONS, (_quote, ask) => `Question:\n${ask(question)}\n\nRespond ONLY with the JSON.`);
}

/**
 * The original question is always searched first; sub-queries are added for recall on
 * multi-hop / cross-document questions. Malformed output → just the question.
 */
export function parsePlan(raw: string, question: string): string[] {
  const obj = parseJsonObject(raw);
  const subs = Array.isArray(obj?.sub_queries)
    ? (obj!.sub_queries as unknown[]).filter((q): q is string => typeof q === "string")
    : [];
  return uniqueQueries([question, ...subs]).slice(0, AGENT_LIMITS.maxQueries);
}

// ---------------------------------------------------------------- merge

/** Merge new search results into the pool: de-dup by chunk id, keep the higher score. */
export function mergeChunks(pool: RetrievalResult[], incoming: RetrievalResult[]): RetrievalResult[] {
  const byId = new Map<string, RetrievalResult>();
  for (const c of [...pool, ...incoming]) {
    const prev = byId.get(c.id);
    if (!prev || (c.score ?? 0) > (prev.score ?? 0)) byId.set(c.id, c);
  }
  return [...byId.values()].sort((a, b) => (b.score ?? 0) - (a.score ?? 0));
}

// ---------------------------------------------------------------- grade

export type Grade = {
  /** Chunk ids the grader judged useful, in pool order. */
  relevantIds: string[];
  sufficient: boolean;
  /** A new search query for what is still missing; null when none was given. */
  followUpQuery: string | null;
  /** False when the model output could not be parsed (fail-open default was used). */
  parsed: boolean;
};

/** Chunks the grader sees: the top of the pool, previews only, to bound tokens. */
export function gradeWindow(pool: RetrievalResult[]): RetrievalResult[] {
  return pool.slice(0, AGENT_LIMITS.maxGradeChunks);
}

const GRADE_INSTRUCTIONS = `You grade retrieved passages for a question-answering system. The user message has the question and the numbered passages.

1. "relevant": indices of passages that contain information needed to answer the question.
2. "sufficient": true if the relevant passages together are enough to answer the question fully.
3. "follow_up_query": if not sufficient, ONE short search query for the missing information; otherwise null.

Respond ONLY with JSON: {"relevant": [0, 2], "sufficient": true, "follow_up_query": null}`;

export function buildGradePrompt(question: string, window: RetrievalResult[]): LlmPrompt {
  return isolatedPrompt(GRADE_INSTRUCTIONS, (quote, ask) => {
    const passages = window
      .map((c, i) => {
        const preview = oneLine(c.content.slice(0, AGENT_LIMITS.gradePreviewChars), AGENT_LIMITS.gradePreviewChars);
        return `[${i}]\n${quote(`(${oneLine(c.documentName)}, chunk ${c.chunkIndex}) ${preview}`)}`;
      })
      .join("\n\n");
    return `Question:\n${ask(question)}\n\nPassages:\n${passages}\n\nRespond ONLY with the JSON.`;
  });
}

/**
 * Fail-open: unparseable output counts as "everything relevant, sufficient" so the agent
 * answers from what it has instead of looping or erroring.
 */
export function parseGrade(raw: string, window: RetrievalResult[]): Grade {
  const allIds = window.map((c) => c.id);
  const obj = parseJsonObject(raw);
  if (!obj || typeof obj.sufficient !== "boolean") {
    return { relevantIds: allIds, sufficient: true, followUpQuery: null, parsed: false };
  }
  const picked = new Set<number>();
  if (Array.isArray(obj.relevant)) {
    for (const i of obj.relevant) {
      if (typeof i === "number" && Number.isInteger(i) && i >= 0 && i < window.length) picked.add(i);
    }
  }
  const relevantIds = window.filter((_, i) => picked.has(i)).map((c) => c.id);
  const fq = typeof obj.follow_up_query === "string" ? normalizeQuery(obj.follow_up_query) : "";
  return {
    relevantIds,
    sufficient: obj.sufficient,
    followUpQuery: !obj.sufficient && fq ? fq : null,
    parsed: true,
  };
}

// ---------------------------------------------------------------- answer

/**
 * Context for the answer: graded-relevant chunks (best first), else a small top-scored
 * fallback so the model can say what is missing. `relevantIds === null` = never graded.
 */
export function selectContext(
  pool: RetrievalResult[],
  relevantIds: string[] | null,
  limit: number = AGENT_LIMITS.maxContextChunks
): RetrievalResult[] {
  if (relevantIds === null) return pool.slice(0, limit);
  const keep = new Set(relevantIds);
  const relevant = pool.filter((c) => keep.has(c.id));
  if (relevant.length) return relevant.slice(0, limit);
  return pool.slice(0, Math.min(limit, AGENT_LIMITS.fallbackContextChunks));
}
