import { describe, expect, it, vi } from "vitest";
import { END } from "@langchain/langgraph";
import { buildAgentGraph, nextAfterGrade, type AgentDeps, type AgentStep } from "@/lib/agent/graph";
import {
  AGENT_LIMITS,
  buildAnswerPrompt,
  mergeChunks,
  parseGrade,
  parsePlan,
  selectContext,
  uniqueQueries,
} from "@/lib/agent/prompts";
import type { RetrievalResult } from "@/lib/retrievalResult";

function chunk(id: string, score = 0.5, content = `text of ${id}`): RetrievalResult {
  return {
    id,
    documentId: "d1",
    documentName: "doc.txt",
    chunkIndex: Number(id.replace(/\D/g, "")) || 0,
    content,
    contentSnippet: content.slice(0, 20),
    score,
  };
}

// ---------------------------------------------------------------- parsers

describe("parsePlan", () => {
  it("always searches the original question first", () => {
    expect(parsePlan('{"sub_queries": ["alpha revenue", "beta revenue"]}', "Compare alpha and beta")).toEqual([
      "Compare alpha and beta",
      "alpha revenue",
      "beta revenue",
    ]);
  });

  it("caps total queries and drops duplicates of the question", () => {
    const out = parsePlan('{"sub_queries": ["Q", "a", "b", "c", "d"]}', "q");
    expect(out).toEqual(["q", "a", "b"]);
    expect(out.length).toBe(AGENT_LIMITS.maxQueries);
  });

  it("tolerates prose and code fences around the JSON", () => {
    expect(parsePlan('Sure!\n```json\n{"sub_queries": ["x"]}\n```', "q")).toEqual(["q", "x"]);
  });

  it.each(["", "not json", '{"sub_queries": "x"}', "[1,2]", '{"sub_queries": [1, null, "  "]}'])(
    "falls back to just the question on %j",
    (raw) => {
      expect(parsePlan(raw, "the question")).toEqual(["the question"]);
    }
  );
});

describe("parseGrade", () => {
  const window = [chunk("c0"), chunk("c1"), chunk("c2")];

  it("maps indices to ids and keeps follow-up only when insufficient", () => {
    expect(parseGrade('{"relevant":[2,0],"sufficient":false,"follow_up_query":"more about x"}', window)).toEqual({
      relevantIds: ["c0", "c2"],
      sufficient: false,
      followUpQuery: "more about x",
      parsed: true,
    });
    expect(parseGrade('{"relevant":[1],"sufficient":true,"follow_up_query":"ignored"}', window).followUpQuery).toBeNull();
  });

  it("ignores out-of-range, negative, duplicate and non-integer indices", () => {
    expect(parseGrade('{"relevant":[1,1,-1,3,0.5,"0"],"sufficient":true}', window).relevantIds).toEqual(["c1"]);
  });

  it("fails open (all relevant, sufficient) on malformed output", () => {
    for (const raw of ["", "nope", '{"relevant":[0]}', '{"sufficient":"yes"}']) {
      expect(parseGrade(raw, window)).toEqual({
        relevantIds: ["c0", "c1", "c2"],
        sufficient: true,
        followUpQuery: null,
        parsed: false,
      });
    }
  });
});

describe("mergeChunks / selectContext / uniqueQueries", () => {
  it("de-dups by id keeping the higher score, sorted best first", () => {
    const merged = mergeChunks([chunk("a", 0.2), chunk("b", 0.9)], [chunk("a", 0.7), chunk("c", 0.1)]);
    expect(merged.map((c) => [c.id, c.score])).toEqual([["b", 0.9], ["a", 0.7], ["c", 0.1]]);
  });

  it("uses graded chunks, falls back to a small top slice when none were relevant", () => {
    const pool = Array.from({ length: 12 }, (_, i) => chunk(`c${i}`, 1 - i / 100));
    expect(selectContext(pool, ["c5", "c1"]).map((c) => c.id)).toEqual(["c1", "c5"]);
    expect(selectContext(pool, []).length).toBe(AGENT_LIMITS.fallbackContextChunks);
    expect(selectContext(pool, null).length).toBe(AGENT_LIMITS.maxContextChunks);
    expect(selectContext(pool, pool.map((c) => c.id), 3).map((c) => c.id)).toEqual(["c0", "c1", "c2"]);
    expect(selectContext(pool, [], 2).length).toBe(2);
  });

  it("normalizes whitespace and de-dups case-insensitively", () => {
    expect(uniqueQueries(["  A  b ", "a B", "", "c"])).toEqual(["A b", "c"]);
  });
});

describe("buildAnswerPrompt", () => {
  it("numbers sources in context order and keeps the metadata contract", () => {
    const p = buildAnswerPrompt("Q?", [chunk("c3"), chunk("c1")], [{ role: "user", text: "hi" }]);
    expect(p.indexOf("[Source 1] (from: doc.txt, chunk 3)")).toBeLessThan(p.indexOf("[Source 2] (from: doc.txt, chunk 1)"));
    expect(p).toContain("user: hi");
    expect(p).toContain("<metadata>");
  });

  it("states explicitly when there is no context", () => {
    expect(buildAnswerPrompt("Q?", [])).toContain("(no relevant passages were found)");
  });
});

// ---------------------------------------------------------------- routing

describe("nextAfterGrade", () => {
  const base = { sufficient: false, round: 1, followUpQuery: "new q", searched: ["q"] };
  it("loops only when insufficient, under the round cap, with a genuinely new query", () => {
    expect(nextAfterGrade(base)).toBe("retrieve");
    expect(nextAfterGrade({ ...base, sufficient: true })).toBe(END);
    expect(nextAfterGrade({ ...base, round: AGENT_LIMITS.maxRounds })).toBe(END);
    expect(nextAfterGrade({ ...base, followUpQuery: null })).toBe(END);
    expect(nextAfterGrade({ ...base, followUpQuery: "Q", searched: ["q"] })).toBe(END);
  });
});

// ---------------------------------------------------------------- whole graph

type Script = { plan?: string | Error; grade?: (string | Error)[] };

function fakeDeps(results: Record<string, RetrievalResult[] | Error>, script: Script) {
  const grades = [...(script.grade ?? [])];
  const llm = vi.fn(async (name: "plan" | "grade") => {
    const next = name === "plan" ? script.plan ?? '{"sub_queries": []}' : grades.shift() ?? '{"relevant":[],"sufficient":true}';
    if (next instanceof Error) throw next;
    return next;
  });
  const search = vi.fn(async (q: string) => {
    const r = results[q] ?? [];
    if (r instanceof Error) throw r;
    return r;
  });
  return { deps: { llm, search } satisfies AgentDeps, llm, search };
}

async function run(deps: AgentDeps, question = "q") {
  return buildAgentGraph(deps).invoke({ question });
}

describe("agent graph", () => {
  it("simple question: one round, grader filters the pool", async () => {
    const { deps, llm, search } = fakeDeps(
      { q: [chunk("c1", 0.9), chunk("c2", 0.8)] },
      { grade: ['{"relevant":[0],"sufficient":true}'] }
    );
    const s = await run(deps);
    expect(search).toHaveBeenCalledTimes(1);
    expect(llm).toHaveBeenCalledTimes(2); // plan + grade
    expect(s.round).toBe(1);
    expect(s.relevantIds).toEqual(["c1"]);
    expect(s.steps.map((x: AgentStep) => x.node)).toEqual(["plan", "retrieve", "grade"]);
  });

  it("multi-hop: searches sub-queries in parallel and merges them", async () => {
    const { deps, search } = fakeDeps(
      { q: [chunk("c1", 0.5)], a: [chunk("c2", 0.9), chunk("c1", 0.6)], b: [chunk("c3", 0.4)] },
      { plan: '{"sub_queries":["a","b"]}', grade: ['{"relevant":[0,1,2],"sufficient":true}'] }
    );
    const s = await run(deps);
    expect(search.mock.calls.map((c) => c[0])).toEqual(["q", "a", "b"]);
    expect(s.chunks.map((c: RetrievalResult) => c.id)).toEqual(["c2", "c1", "c3"]);
    expect(s.chunks.find((c: RetrievalResult) => c.id === "c1")?.score).toBe(0.6);
  });

  it("corrective loop: insufficient grade triggers exactly one follow-up round", async () => {
    const { deps, search, llm } = fakeDeps(
      { q: [chunk("c1")], more: [chunk("c9", 0.95)] },
      {
        grade: [
          '{"relevant":[0],"sufficient":false,"follow_up_query":"more"}',
          '{"relevant":[0,1],"sufficient":false,"follow_up_query":"even more"}',
        ],
      }
    );
    const s = await run(deps);
    expect(search.mock.calls.map((c) => c[0])).toEqual(["q", "more"]);
    expect(llm).toHaveBeenCalledTimes(3); // plan + 2 grades — capped, no third round
    expect(s.round).toBe(AGENT_LIMITS.maxRounds);
    expect(s.relevantIds).toEqual(["c9", "c1"]);
  });

  it("does not loop on a follow-up it already searched", async () => {
    const { deps, search } = fakeDeps({ q: [chunk("c1")] }, { grade: ['{"relevant":[],"sufficient":false,"follow_up_query":"Q"}'] });
    const s = await run(deps);
    expect(search).toHaveBeenCalledTimes(1);
    expect(s.round).toBe(1);
  });

  it("skips the second grade when the follow-up search adds nothing new", async () => {
    const { deps, llm, search } = fakeDeps(
      { q: [chunk("c1")], other: [chunk("c1")] },
      { grade: ['{"relevant":[],"sufficient":false,"follow_up_query":"other"}'] }
    );
    const s = await run(deps);
    expect(search).toHaveBeenCalledTimes(2);
    expect(llm).toHaveBeenCalledTimes(2); // plan + first grade only
    expect(s.steps.at(-1)).toMatchObject({ node: "grade", round: 2, unchanged: true });
    expect(s.relevantIds).toEqual([]); // first verdict kept → fallback context
  });

  it("empty retrieval: skips the grade LLM call and stops", async () => {
    const { deps, llm } = fakeDeps({}, {});
    const s = await run(deps);
    expect(llm).toHaveBeenCalledTimes(1); // plan only
    expect(s.relevantIds).toEqual([]);
    expect(s.sufficient).toBe(false);
  });

  it("fails open when every LLM call throws", async () => {
    const { deps } = fakeDeps({ q: [chunk("c1"), chunk("c2")] }, { plan: new Error("429"), grade: [new Error("429")] });
    const s = await run(deps);
    expect(s.steps[0]).toMatchObject({ node: "plan", fallback: true, queries: ["q"] });
    expect(s.steps[2]).toMatchObject({ node: "grade", fallback: true, sufficient: true });
    expect(s.relevantIds).toBeNull(); // → selectContext uses the top of the pool
  });

  it("tolerates a failing sub-query search", async () => {
    const { deps } = fakeDeps(
      { q: [chunk("c1")], a: new Error("rpc down") },
      { plan: '{"sub_queries":["a"]}', grade: ['{"relevant":[0],"sufficient":true}'] }
    );
    const s = await run(deps);
    expect(s.steps[1]).toMatchObject({ node: "retrieve", failed: 1, found: 1 });
    expect(s.relevantIds).toEqual(["c1"]);
  });
});
