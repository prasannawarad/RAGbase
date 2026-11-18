import { describe, expect, it } from "vitest";
import { createEventDecoder, describeStep, encodeEvent, type AgentEvent } from "@/lib/agent/events";

function decodeAll(chunks: string[]): AgentEvent[] {
  const out: AgentEvent[] = [];
  const d = createEventDecoder((e) => out.push(e));
  chunks.forEach((c) => d.push(c));
  d.end();
  return out;
}

describe("agent NDJSON decoder", () => {
  const events: AgentEvent[] = [
    { type: "step", step: { node: "plan", queries: ["q"], fallback: false } },
    { type: "delta", text: "Hello\nworld {not json}" },
    { type: "done", model: "m", rounds: 1, llmCalls: 3, ms: 10 },
  ];
  const wire = events.map(encodeEvent).join("");

  it("round-trips events, including newlines inside strings", () => {
    expect(decodeAll([wire])).toEqual(events);
  });

  it("is independent of chunk boundaries (byte-at-a-time)", () => {
    expect(decodeAll(wire.split(""))).toEqual(events);
  });

  it("flushes a final line without a trailing newline", () => {
    expect(decodeAll([JSON.stringify(events[0])])).toEqual([events[0]]);
  });

  it("skips blank, malformed and type-less lines", () => {
    expect(decodeAll(["\n\n", "garbage\n", '{"no":"type"}\n', "42\n", encodeEvent(events[1])])).toEqual([events[1]]);
  });
});

describe("describeStep", () => {
  it("summarizes each node kind", () => {
    expect(describeStep({ node: "plan", queries: ["a", "b"], fallback: false })).toBe('Planned 2 searches: "a", "b"');
    expect(describeStep({ node: "plan", queries: ["a"], fallback: true })).toContain("planner unavailable");
    expect(describeStep({ node: "retrieve", round: 2, queries: ["x"], found: 5, added: 1, failed: 1 })).toBe(
      "Round 2: 5 hits, 1 new chunk (1 search failed)"
    );
    const g = { node: "grade" as const, round: 1, relevant: 2, graded: 6, fallback: false };
    expect(describeStep({ ...g, sufficient: true, followUpQuery: null })).toBe("Graded 2/6 relevant: enough to answer");
    expect(describeStep({ ...g, sufficient: false, followUpQuery: "z" })).toContain('follow-up: "z"');
    expect(describeStep({ ...g, graded: 0, relevant: 0, sufficient: false, followUpQuery: null })).toBe("Nothing retrieved to grade");
  });
});
