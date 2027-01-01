/**
 * Corrective-RAG agent as a LangGraph state machine.
 *
 *   START → plan → retrieve → grade ─┬─ sufficient / out of rounds / nothing new → END
 *                    ▲               │
 *                    └── follow-up ──┘   (at most AGENT_LIMITS.maxRounds retrieve rounds)
 *
 * The graph decides *which context is good enough*; streaming the final answer happens in
 * the route after END, so it can reuse the provider streaming fallback chain.
 *
 * Search and the LLM are injected (`AgentDeps`) — the graph never touches Supabase or a
 * provider SDK, so routing is unit-tested with fakes (`tests/agent.test.ts`). Every LLM step
 * fails open: an error or malformed JSON degrades toward plain one-shot RAG, never a 500.
 */

import { Annotation, END, START, StateGraph } from "@langchain/langgraph";
import type { LlmPrompt } from "@/lib/llmSecurity/prompt";
import type { RetrievalResult } from "@/lib/retrievalResult";
import {
  AGENT_LIMITS,
  buildGradePrompt,
  buildPlanPrompt,
  gradeWindow,
  mergeChunks,
  parseGrade,
  parsePlan,
  uniqueQueries,
} from "@/lib/agent/prompts";

export type AgentDeps = {
  /** One search query → ranked results for the calling user (RLS-scoped in production). */
  search: (query: string) => Promise<RetrievalResult[]>;
  /** Small JSON-producing LLM call. `name` labels the step for tracing. */
  llm: (name: "plan" | "grade", prompt: LlmPrompt) => Promise<string>;
};

export type AgentStep =
  | { node: "plan"; queries: string[]; fallback: boolean }
  | { node: "retrieve"; round: number; queries: string[]; found: number; added: number; failed: number }
  | {
      node: "grade";
      round: number;
      relevant: number;
      graded: number;
      sufficient: boolean;
      followUpQuery: string | null;
      fallback: boolean;
      /** Follow-up round added no chunks; grading was skipped. */
      unchanged?: boolean;
    };

const AgentState = Annotation.Root({
  question: Annotation<string>(),
  /** Queries to run in the next retrieve round. */
  queries: Annotation<string[]>({ reducer: (_, next) => next, default: () => [] }),
  /** Every query already searched — a follow-up that repeats one is pointless. */
  searched: Annotation<string[]>({ reducer: (prev, next) => [...prev, ...next], default: () => [] }),
  round: Annotation<number>({ reducer: (_, next) => next, default: () => 0 }),
  /** Chunks the latest retrieve round added to the pool. */
  lastAdded: Annotation<number>({ reducer: (_, next) => next, default: () => 0 }),
  /** De-duplicated pool across all rounds, best score first. */
  chunks: Annotation<RetrievalResult[]>({ reducer: (_, next) => next, default: () => [] }),
  /** null = never graded (or grading failed open). */
  relevantIds: Annotation<string[] | null>({ reducer: (_, next) => next, default: () => null }),
  sufficient: Annotation<boolean>({ reducer: (_, next) => next, default: () => false }),
  followUpQuery: Annotation<string | null>({ reducer: (_, next) => next, default: () => null }),
  steps: Annotation<AgentStep[]>({ reducer: (prev, next) => [...prev, ...next], default: () => [] }),
});

export type AgentStateType = typeof AgentState.State;

/** Pure routing decision after a grade — exported for tests. */
export function nextAfterGrade(s: Pick<AgentStateType, "sufficient" | "round" | "followUpQuery" | "searched">): "retrieve" | typeof END {
  if (s.sufficient) return END;
  if (s.round >= AGENT_LIMITS.maxRounds) return END;
  if (!s.followUpQuery) return END;
  const asked = new Set(s.searched.map((q) => q.toLowerCase()));
  if (asked.has(s.followUpQuery.toLowerCase())) return END;
  return "retrieve";
}

export function buildAgentGraph(deps: AgentDeps) {
  const plan = async (s: AgentStateType) => {
    let queries: string[];
    let fallback = false;
    try {
      queries = parsePlan(await deps.llm("plan", buildPlanPrompt(s.question)), s.question);
    } catch {
      queries = uniqueQueries([s.question]);
      fallback = true;
    }
    return { queries, steps: [{ node: "plan", queries, fallback } satisfies AgentStep] };
  };

  const retrieve = async (s: AgentStateType) => {
    const round = s.round + 1;
    const settled = await Promise.allSettled(s.queries.map((q) => deps.search(q)));
    const incoming = settled.flatMap((r) => (r.status === "fulfilled" ? r.value : []));
    const failed = settled.filter((r) => r.status === "rejected").length;
    const chunks = mergeChunks(s.chunks, incoming);
    const step: AgentStep = {
      node: "retrieve",
      round,
      queries: s.queries,
      found: incoming.length,
      added: chunks.length - s.chunks.length,
      failed,
    };
    return { round, chunks, lastAdded: chunks.length - s.chunks.length, searched: s.queries, steps: [step] };
  };

  const grade = async (s: AgentStateType) => {
    if (s.round > 1 && s.lastAdded === 0) {
      // The follow-up search found nothing new: the pool is unchanged, so a re-grade can't
      // change the verdict. Keep the previous grade and stop (saves one LLM call).
      const step: AgentStep = {
        node: "grade", round: s.round, relevant: s.relevantIds?.length ?? 0, graded: 0,
        sufficient: false, followUpQuery: null, fallback: false, unchanged: true,
      };
      return { followUpQuery: null, steps: [step] };
    }
    const window = gradeWindow(s.chunks);
    if (!window.length) {
      // Nothing to grade — skip the LLM call. A follow-up search with the same question
      // would return nothing again, so leave followUpQuery null and stop.
      const step: AgentStep = {
        node: "grade", round: s.round, relevant: 0, graded: 0,
        sufficient: false, followUpQuery: null, fallback: false,
      };
      return { relevantIds: [] as string[], sufficient: false, followUpQuery: null, steps: [step] };
    }
    let g: ReturnType<typeof parseGrade>;
    try {
      g = parseGrade(await deps.llm("grade", buildGradePrompt(s.question, window)), window);
    } catch {
      g = { relevantIds: window.map((c) => c.id), sufficient: true, followUpQuery: null, parsed: false };
    }
    const step: AgentStep = {
      node: "grade",
      round: s.round,
      relevant: g.relevantIds.length,
      graded: window.length,
      sufficient: g.sufficient,
      followUpQuery: g.followUpQuery,
      fallback: !g.parsed,
    };
    return {
      relevantIds: g.parsed ? g.relevantIds : null,
      sufficient: g.sufficient,
      followUpQuery: g.followUpQuery,
      queries: g.followUpQuery ? [g.followUpQuery] : [],
      steps: [step],
    };
  };

  return new StateGraph(AgentState)
    .addNode("plan", plan)
    .addNode("retrieve", retrieve)
    .addNode("grade", grade)
    .addEdge(START, "plan")
    .addEdge("plan", "retrieve")
    .addEdge("retrieve", "grade")
    .addConditionalEdges("grade", nextAfterGrade, ["retrieve", END])
    .compile();
}
