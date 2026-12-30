import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { encodeEvent, type AgentEvent } from "@/lib/agent/events";
import { consumeAgentResponse, consumeRagChatResponse, parseStreamedResponse } from "@/lib/client/chat";
import type { RetrievalResult } from "@/lib/retrievalResult";

beforeEach(() => {
  vi.spyOn(console, "error").mockImplementation(() => {});
});
afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

/** Serve `parts` as a streamed body; `broken` makes the reader throw after them, like a dropped connection. */
function stream(parts: string[], { broken = false, headers = {} }: { broken?: boolean; headers?: Record<string, string> } = {}) {
  const queue = parts.map((p) => new TextEncoder().encode(p));
  const body = new ReadableStream<Uint8Array>({
    pull(c) {
      const next = queue.shift();
      if (next) c.enqueue(next);
      else if (broken) c.error(new TypeError("network error"));
      else c.close();
    },
  });
  vi.stubGlobal("fetch", async () => new Response(body, { status: 200, headers }));
}

const META = '<metadata>{"confidence":"high","sources_used":[1],"key_entities":[],"follow_up_questions":[]}</metadata>';

describe("agent stream", () => {
  const source = { id: "c1", content: "x" } as RetrievalResult;
  const context: AgentEvent = { type: "context", results: [source] };
  const delta = (text: string): AgentEvent => ({ type: "delta", text });
  const done: AgentEvent = { type: "done", model: "m", rounds: 1, llmCalls: 2, ms: 1 };
  const error: AgentEvent = { type: "error", message: "provider failed" };
  const ask = (events: AgentEvent[], broken = false) => {
    stream(events.map(encodeEvent), { broken });
    return consumeAgentResponse(
      { question: "q", topK: 5, useHybrid: true, history: [] },
      { step: () => {}, context: () => {}, delta: () => {} }
    );
  };

  it("done: complete, no notice", async () => {
    const r = await ask([context, delta("Full answer. "), delta(META), done]);
    expect(r).toMatchObject({ interrupted: false, context: [source] });
    expect(parseStreamedResponse(r.raw)).toMatchObject({ answer: "Full answer.", metadata: { confidence: "high" } });
  });

  it.each([
    ["error after text", [context, delta("Half an ans"), error], false],
    ["silent close", [context, delta("Half an ans")], false],
    ["reader throw", [context, delta("Half an ans")], true],
  ])("%s: keeps the partial answer and its sources", async (_name, events, broken) => {
    const r = await ask(events as AgentEvent[], broken as boolean);
    expect(r).toMatchObject({ interrupted: true, context: [source] });
    expect(parseStreamedResponse(r.raw).answer).toBe("Half an ans");
  });

  it("error before any text: throws the server's message", async () => {
    await expect(ask([context, error])).rejects.toThrow("provider failed");
  });

  it("reader throw before any text: throws", async () => {
    await expect(ask([context], true)).rejects.toThrow("network error");
  });

  it.each([
    ["silent close", [context]],
    ["no events at all", []],
    ["done without any text", [context, done]],
    ["done with only a metadata block", [context, delta(META), done]],
  ])("%s: throws instead of showing an empty answer", async (_name, events) => {
    await expect(ask(events as AgentEvent[])).rejects.toThrow("no answer");
  });
});

describe("chat stream", () => {
  const text = { "X-Chat-Stream": "1", "Content-Type": "text/plain; charset=utf-8" };
  const ask = (parts: string[], broken = false) => {
    stream(parts, { broken, headers: text });
    return consumeRagChatResponse({ question: "p", chunkIds: [], history: [] }, () => {});
  };

  it("normal end: complete, no notice", async () => {
    const r = await ask(["Full ", "answer.\n", META]);
    expect(r.interrupted).toBe(false);
    expect(parseStreamedResponse(r.raw).answer).toBe("Full answer.");
  });

  it("normal end without metadata is still complete", async () => {
    expect((await ask(["Full answer."])).interrupted).toBe(false);
  });

  it("reader throw after text: keeps the partial answer", async () => {
    const r = await ask(["Half an ", "ans"], true);
    expect(r.interrupted).toBe(true);
    expect(parseStreamedResponse(r.raw)).toMatchObject({ answer: "Half an ans", metadata: { confidence: "medium" } });
  });

  it.each(["<metadata>", '<metadata>{"confidence":"hi', "<metad"])("never shows a cut-off metadata block (%s)", async (cut) => {
    const r = await ask([`Answer text.\n\n${cut}`], true);
    expect(parseStreamedResponse(r.raw)).toMatchObject({ answer: "Answer text.", metadata: { confidence: "medium" } });
  });

  it("reader throw before any text: throws", async () => {
    await expect(ask([], true)).rejects.toThrow("network error");
  });

  it.each([[[]], [[META]], [["  \n"]]])("an empty stream throws instead of showing an empty answer (%j)", async (parts) => {
    await expect(ask(parts)).rejects.toThrow("no answer");
  });

  it("JSON fallback is complete", async () => {
    vi.stubGlobal("fetch", async () => new Response(JSON.stringify({ mode: "text", text: `Hi ${META}` })));
    expect((await consumeRagChatResponse({ question: "p", chunkIds: [], history: [] }, () => {})).interrupted).toBe(false);
  });
});
