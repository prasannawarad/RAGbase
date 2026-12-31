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

  const JSON_TYPE = { "Content-Type": "application/json" };
  it("JSON fallback is complete", async () => {
    // M3: a full answer that is nothing but metadata is a failure too, not an empty bubble.
    vi.stubGlobal("fetch", async () => new Response(JSON.stringify({ mode: "text", text: ` ${META}` }), { headers: JSON_TYPE }));
    await expect(consumeRagChatResponse({ question: "q", chunkIds: [], history: [] }, () => {})).rejects.toThrow("no answer");
    vi.stubGlobal("fetch", async () => new Response(JSON.stringify({ mode: "text", text: `Hi ${META}` }), { headers: JSON_TYPE }));
    expect((await consumeRagChatResponse({ question: "p", chunkIds: [], history: [] }, () => {})).interrupted).toBe(false);
  });
});

/** Clear, Clear All or leaving the page: the caller cancelled, so nothing here is an error worth reporting. */
describe("cancelling an answer", () => {
  const body = { question: "q", chunkIds: [], history: [] };
  const modes = [
    ["chat", (signal: AbortSignal, onDelta: () => void) => consumeRagChatResponse(body, onDelta, signal), "Half an ans"],
    ["agent", (signal: AbortSignal, delta: () => void) =>
      consumeAgentResponse({ question: "q", topK: 5, useHybrid: true, history: [] }, { step() {}, context() {}, delta }, signal),
      encodeEvent({ type: "delta", text: "Half an ans" })],
  ] as const;

  /** Behaves like fetch: aborting the signal rejects the call or breaks the body. */
  function abortableFetch(text: string) {
    vi.stubGlobal("fetch", async (_path: string, init: RequestInit) => {
      const signal = init.signal;
      signal?.throwIfAborted();
      return new Response(
        new ReadableStream<Uint8Array>({
          start(c) {
            c.enqueue(new TextEncoder().encode(text));
            if (signal) signal.addEventListener("abort", () => c.error(signal.reason));
            else c.close();
          },
        }),
        { headers: { "X-Chat-Stream": "1" } }
      );
    });
  }

  it.each(modes)("%s: rejects with the abort, not an interrupted answer, and logs nothing", async (_name, ask, text) => {
    abortableFetch(text);
    const cancel = new AbortController();
    await expect(ask(cancel.signal, () => cancel.abort())).rejects.toMatchObject({ name: "AbortError" });
    expect(console.error).not.toHaveBeenCalled();
  });

  it.each(modes)("%s: cancelled before it starts", async (_name, ask, text) => {
    abortableFetch(text);
    await expect(ask(AbortSignal.abort(), () => {})).rejects.toMatchObject({ name: "AbortError" });
    expect(console.error).not.toHaveBeenCalled();
  });
});

it("a metadata tag that has only half arrived is not shown while streaming", async () => {
  const text = `Is a < b? <b>Yes</b>.\n\n${META}`;
  const shown: string[] = [];
  stream([...text], { headers: { "Content-Type": "text/plain", "X-Chat-Stream": "1" } });
  await consumeRagChatResponse({ question: "q", chunkIds: [], history: [] }, (t) => shown.push(t));
  stream([...text].map((c) => encodeEvent({ type: "delta", text: c })).concat(encodeEvent({ type: "done", model: "m", rounds: 1, llmCalls: 1, ms: 1 })));
  await consumeAgentResponse({ question: "q", topK: 5, useHybrid: true, history: [] }, { step() {}, context() {}, delta: (t) => void shown.push(t) });
  expect(shown.length).toBeGreaterThan(text.length);
  expect(shown.filter((t) => t.includes("<m"))).toEqual([]);
  expect(shown.at(-1)).toBe("Is a < b? <b>Yes</b>.");
});
