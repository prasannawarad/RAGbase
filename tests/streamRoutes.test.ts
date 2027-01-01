import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const m = vi.hoisted(() => ({
  embed: vi.fn(),
  search: vi.fn(),
  groq: vi.fn(),
  groqStream: vi.fn(),
  gemini: vi.fn(),
  geminiStream: vi.fn(),
  names: vi.fn(),
}));

vi.mock("@/lib/auth", () => ({ requireUser: async () => ({ ok: true, supabase: {}, user: { id: "user-1" } }) }));
vi.mock("@/lib/api/documents", () => ({ getDocument: async () => ({ text: "doc" }) }));
vi.mock("@/lib/groq", () => ({ groqModelName: () => "groq-m", generateText: m.groq, openGroqChatTextStream: m.groqStream }));
vi.mock("@/lib/gemini", () => ({ GEMINI_TEXT_MODEL: "gemini-m", generateText: m.gemini, openGeminiChatTextStream: m.geminiStream }));
vi.mock("@/lib/embedCache", () => ({ embedQueryCached: m.embed }));
vi.mock("@/lib/search", () => ({ vectorSearch: m.search, hybridSearchDb: m.search }));
vi.mock("@/lib/vectorDocsToRetrieval", () => ({ vectorDocsToRetrievalResults: m.names }));
vi.mock("@/lib/llmSecurity/sources", () => ({
  loadSources: async (_db: unknown, ids: string[]) => ids.map((_id, i) => ({ n: i + 1, documentName: "d", chunkIndex: 0, content: "text" })),
}));

import { POST as agent } from "@/app/api/agent/route";
import { POST as chat } from "@/app/api/chat/route";
import { __resetGuardForTests } from "@/lib/apiGuard";

const enc = new TextEncoder();
/** One token, then either stall or fail. */
const stream = (fail?: Error) => {
  let sent = false;
  return new ReadableStream<Uint8Array>({
    pull(c) {
      if (!sent) return void ((sent = true), c.enqueue(enc.encode("hello")));
      if (fail) return c.error(fail);
      return new Promise<void>(() => {});
    },
  });
};
const post = (path: string, body: unknown) =>
  new Request(`http://localhost${path}`, { method: "POST", body: JSON.stringify(body) });

let lines: string[] = [];
const records = () => lines.map((l) => JSON.parse(l));
const completion = () => records().find((r) => r.msg === "request completed");

beforeEach(() => {
  vi.resetAllMocks();
  __resetGuardForTests();
  lines = [];
  for (const k of ["log", "warn", "error"] as const) {
    vi.spyOn(console, k).mockImplementation((...a: unknown[]) => void lines.push(a.map(String).join(" ")));
  }
  vi.stubEnv("NODE_ENV", "production");
  m.embed.mockResolvedValue({ embedding: [1], cached: false });
  m.search.mockResolvedValue([]);
  m.names.mockResolvedValue([{ id: "c", documentId: "d", documentName: "d", chunkIndex: 0, content: "text", contentSnippet: "" }]);
  m.groq.mockResolvedValue('{"queries":["q"]}');
  m.groqStream.mockImplementation(async () => stream());
});
afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

async function readUntil(res: Response, marker: string) {
  const reader = res.body!.getReader();
  const dec = new TextDecoder();
  let text = "";
  while (!text.includes(marker)) {
    const { done, value } = await reader.read();
    if (done) break;
    text += dec.decode(value);
  }
  return reader;
}

describe("agent completion line", () => {
  it("I2: names the provider when the client aborts mid-answer", async () => {
    const reader = await readUntil(await agent(post("/api/agent", { question: "q" })), '"delta"');
    await reader.cancel();
    expect(completion()).toMatchObject({ outcome: "aborted", provider: "groq" });
  });

  it.each(["groq", "gemini"])("a client that leaves while %s is planning costs no further LLM call or search", async (planner) => {
    const client = new AbortController();
    let release = () => {};
    const planning = new Promise<string>((resolve) => (release = () => resolve('{"sub_queries":[]}')));
    if (planner === "gemini") {
      m.groq.mockRejectedValueOnce(new Error("down"));
      m.gemini.mockReturnValueOnce(planning);
    } else m.groq.mockReturnValueOnce(planning);
    m.search.mockResolvedValue([{ id: "c" }]);
    const req = new Request("http://localhost/api/agent", { method: "POST", body: JSON.stringify({ question: "q" }), signal: client.signal });
    await agent(req);
    await new Promise((r) => setTimeout(r, 20));
    const before = m.groq.mock.calls.length + m.gemini.mock.calls.length;
    client.abort();
    release();
    await new Promise((r) => setTimeout(r, 50));
    expect(m.groq.mock.calls.length + m.gemini.mock.calls.length).toBe(before);
    expect(m.search).not.toHaveBeenCalled();
    expect(m.groqStream).not.toHaveBeenCalled();
    expect(completion()).toMatchObject({ outcome: "aborted" });
  });

  it("R8: a client that leaves during the database search costs no name lookup", async () => {
    const client = new AbortController();
    let found = (_: unknown) => {};
    m.search.mockReturnValueOnce(new Promise((r) => (found = r)));
    await agent(new Request("http://localhost/api/agent", { method: "POST", body: JSON.stringify({ question: "q" }), signal: client.signal }));
    await vi.waitFor(() => expect(m.search).toHaveBeenCalled());
    client.abort();
    found([{ id: "c" }]);
    await new Promise((r) => setTimeout(r, 50));
    expect(m.names).not.toHaveBeenCalled();
  });

  it.each([
    ["database", () => m.search.mockRejectedValue(new Error("match_chunks: PRIVATE QUESTION", { cause: { code: "PGRST002" } })), "PGRST002"],
    ["embedding", () => m.embed.mockRejectedValue(new Error("PRIVATE QUESTION")), undefined],
  ])("I3: a failed %s search warns and marks the line, and the agent still answers", async (stage, breakIt, code) => {
    breakIt();
    m.groqStream.mockImplementation(async () => new Response("answer").body!);
    const text = await (await agent(post("/api/agent", { question: "PRIVATE QUESTION" }))).text();
    expect(text).toContain('"type":"done"');
    const warn = records().find((r) => r.msg === "agent search failed");
    expect(warn).toMatchObject({ level: "warn", stage, ...(code && { code }) });
    expect(completion()).toMatchObject({ outcome: "completed", failedSearches: 1 });
    expect(lines.join()).not.toContain("PRIVATE");
  });
});

describe("the client leaves", () => {
  const ID = "11111111-1111-4111-8111-111111111111";
  const later = () => {
    let fail = () => {};
    const promise = new Promise<never>((_, reject) => (fail = () => reject(new Error("down"))));
    return { promise, fail };
  };
  const send = (body: object, signal: AbortSignal) =>
    chat(new Request("http://localhost/api/chat", { method: "POST", body: JSON.stringify(body), signal }));
  const answer = { mode: "answer", question: "p", chunkIds: [ID] };

  it.each([
    ["the first stream", answer, () => [m.groqStream], [m.geminiStream, m.groq, m.gemini]],
    ["the second stream", answer, () => (m.groqStream.mockRejectedValue(new Error("down")), [m.geminiStream]), [m.groq, m.gemini]],
    ["the first full answer", answer, () => (m.groqStream.mockRejectedValue(new Error("down")), m.geminiStream.mockRejectedValue(new Error("down")), [m.groq]), [m.gemini]],
    ["a summary", { mode: "summary", documentId: ID }, () => [m.groq], [m.gemini]],
  ])("M2: during %s, no fallback provider is called and nothing is reported as an outage", async (_name, body, arrange, never) => {
    const client = new AbortController();
    const { promise, fail } = later();
    arrange()[0]!.mockReturnValue(promise);
    const res = send(body, client.signal);
    await new Promise((r) => setTimeout(r, 20));
    const before = records().length;
    client.abort();
    fail();
    await res;
    for (const provider of never as typeof m.groq[]) expect(provider).not.toHaveBeenCalled();
    expect(completion()).toMatchObject({ outcome: "aborted", level: "warn" });
    expect(records()).toHaveLength(before + 1);
  });

  it("M11: during the query embedding, the agent starts no database search", async () => {
    const client = new AbortController();
    let embedded = () => {};
    m.embed.mockReturnValue(new Promise((r) => (embedded = () => r({ embedding: [1] }))));
    await agent(new Request("http://localhost/api/agent", { method: "POST", body: JSON.stringify({ question: "q" }), signal: client.signal }));
    await new Promise((r) => setTimeout(r, 20));
    expect(m.embed).toHaveBeenCalled();
    client.abort();
    embedded();
    await new Promise((r) => setTimeout(r, 50));
    expect(m.search).not.toHaveBeenCalled();
    expect(records().filter((r) => r.msg === "agent search failed")).toEqual([]);
  });
});

describe("chat", () => {
  it("I1: a mid-stream provider error leaks nothing and still reads as truncated", async () => {
    m.groqStream.mockImplementation(async () => stream(new Error("echo: PRIVATE SENTENCE")));
    const res = await chat(post("/api/chat", { mode: "answer", question: "p", chunkIds: ["11111111-1111-4111-8111-111111111111"] }));
    await expect(res.text()).rejects.toThrow("upstream stream failed");
    expect(lines.join()).not.toContain("PRIVATE");
    expect(completion()).toMatchObject({ outcome: "error", provider: "groq" });
  });

  it("M5: a summary that falls back to Gemini logs the Groq failure", async () => {
    m.groq.mockRejectedValue(new Error("quota"));
    m.gemini.mockResolvedValue('{"summary":"s"}');
    await chat(post("/api/chat", { mode: "summary", documentId: "11111111-1111-4111-8111-111111111111" }));
    expect(records().some((r) => r.level === "warn" && r.msg === "summary: groq failed")).toBe(true);
  });

  it("M6: a hanging Sentry neither delays the stream nor inflates durationMs", async () => {
    vi.stubEnv("SENTRY_DSN", "https://abc@o1.ingest.sentry.io/42");
    vi.stubGlobal("fetch", vi.fn(() => new Promise(() => {})));
    m.groqStream.mockImplementation(async () => stream(new Error("x")));
    const started = Date.now();
    await expect((await chat(post("/api/chat", { mode: "answer", question: "p", chunkIds: ["11111111-1111-4111-8111-111111111111"] }))).text()).rejects.toThrow();
    expect(Date.now() - started).toBeLessThan(500);
    expect(completion().durationMs).toBeLessThan(500);
  });
});
