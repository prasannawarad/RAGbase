import { AsyncLocalStorage } from "node:async_hooks";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const m = vi.hoisted(() => ({
  after: vi.fn(),
  embed: vi.fn(),
  search: vi.fn(),
  groqStream: vi.fn(),
  groqText: vi.fn(),
  geminiStream: vi.fn(),
  store: {} as Record<string, ReturnType<typeof vi.fn>>,
  from: vi.fn(),
}));

vi.mock("next/server", async (original) => ({ ...(await original<typeof import("next/server")>()), after: m.after }));
vi.mock("@/lib/auth", () => ({
  requireUser: async () => ({ ok: true, supabase: { from: m.from }, user: { id: "user-1" } }),
}));
vi.mock("@/lib/groq", () => ({
  groqModelName: () => "groq-m",
  generateText: m.groqText,
  openGroqChatTextStream: m.groqStream,
}));
vi.mock("@/lib/gemini", () => ({ GEMINI_TEXT_MODEL: "gemini-m", generateText: vi.fn(), openGeminiChatTextStream: m.geminiStream, embedTexts: vi.fn() }));
vi.mock("@/lib/embedCache", () => ({ embedQueryCached: m.embed }));
vi.mock("@/lib/search", () => ({ vectorSearch: m.search, hybridSearchDb: m.search }));
vi.mock("@/lib/vectorDocsToRetrieval", () => ({
  vectorDocsToRetrievalResults: async () => [{ id: "c", documentId: "d", documentName: "d", chunkIndex: 0, content: "text", contentSnippet: "" }],
}));
vi.mock("@/lib/llmSecurity/sources", () => ({
  loadSources: async (_db: unknown, ids: string[]) => ids.map((_id, i) => ({ n: i + 1, documentName: "d", chunkIndex: 0, content: "text" })),
}));
vi.mock("@/lib/ingestStore", async (original) => ({
  ...(await original<typeof import("@/lib/ingestStore")>()),
  supabaseIngestStore: () => m.store,
}));

import { POST as agent } from "@/app/api/agent/route";
import { POST as chat } from "@/app/api/chat/route";
import { POST as ingest } from "@/app/api/ingest/route";
import { POST as processIngest } from "@/app/api/ingest/[id]/process/route";
import { __resetGuardForTests } from "@/lib/apiGuard";
import { databaseError, redact } from "@/lib/logger";

const enc = new TextEncoder();
/** One token, then fail. */
const failing = () => {
  let sent = false;
  return new ReadableStream<Uint8Array>({
    pull(c) {
      if (!sent) return void ((sent = true), c.enqueue(enc.encode("hello")));
      c.error(new Error("PRIVATE provider text"));
    },
  });
};
const post = (path: string, body: unknown) =>
  new Request(`http://localhost${path}`, { method: "POST", body: JSON.stringify(body) });

/** Stands in for Next's request scope: after() throws outside it. */
const scope = new AsyncLocalStorage<boolean>();
let lines: string[] = [];
let registered = 0;
const records = () => lines.map((l) => JSON.parse(l));
/** The server reads the body later, from outside the handler's async context. */
const later = () => new Promise((r) => setTimeout(r, 10));

beforeEach(() => {
  vi.resetAllMocks();
  __resetGuardForTests();
  lines = [];
  registered = 0;
  for (const k of ["log", "warn", "error"] as const) {
    vi.spyOn(console, k).mockImplementation((...a: unknown[]) => void lines.push(a.map(String).join(" ")));
  }
  vi.stubEnv("NODE_ENV", "production");
  m.after.mockImplementation(() => {
    if (!scope.getStore()) throw new Error("called outside a request scope");
    registered++;
  });
  m.embed.mockResolvedValue({ embedding: [1], cached: false });
  m.search.mockResolvedValue([]);
  m.groqText.mockResolvedValue('{"queries":["q"]}');
  m.groqStream.mockImplementation(async () => failing());
});
afterEach(() => {
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

describe("R1: background error delivery is registered from stream callbacks", () => {
  it("chat", async () => {
    const res = await scope.run(true, () => chat(post("/api/chat", { mode: "answer", question: "p", chunkIds: ["11111111-1111-4111-8111-111111111111"] })));
    await later();
    await expect(res.text()).rejects.toThrow();
    expect(registered).toBe(1);
  });

  it("agent", async () => {
    const res = await scope.run(true, () => agent(post("/api/agent", { question: "q" })));
    await later();
    await res.text();
    expect(registered).toBe(1);
  });
});

describe("agent truncation", () => {
  it("ends with a generic error event instead of done, keeping the partial text", async () => {
    const res = await agent(post("/api/agent", { question: "q" }));
    const events = (await res.text()).trim().split("\n").map((l) => JSON.parse(l));
    expect(events.filter((e) => e.type === "delta").map((e) => e.text)).toEqual(["hello"]);
    expect(events.at(-1)).toEqual({ type: "error", message: "The answer was cut off before it finished" });
    expect(events.some((e) => e.type === "done")).toBe(false);
    expect(records().find((r) => r.msg === "request completed")).toMatchObject({ outcome: "error" });
  });

  it("the no-provider fallback text still ends with done", async () => {
    m.groqStream.mockRejectedValue(new Error("down"));
    m.geminiStream.mockRejectedValue(new Error("down"));
    m.groqText.mockReset().mockResolvedValueOnce('{"queries":["q"]}').mockRejectedValue(new Error("down"));
    const text = await (await agent(post("/api/agent", { question: "q" }))).text();
    expect(text.trim().split("\n").at(-1)).toContain('"type":"done","model":"fallback"');
  });
});

describe("R3: agent embedding failures", () => {
  it("log the provider's status and code", async () => {
    m.embed.mockRejectedValue(Object.assign(new Error("PRIVATE"), { status: 429, code: "RESOURCE_EXHAUSTED" }));
    await (await agent(post("/api/agent", { question: "q" }))).text();
    expect(records().find((r) => r.msg === "agent search failed")).toMatchObject({
      stage: "embedding",
      err: { status: 429, code: "RESOURCE_EXHAUSTED", provider: "gemini" },
    });
    expect(lines.join()).not.toContain("PRIVATE");
  });
});

// Unquoted and quoted alike: none of these may survive.
const PG = [
  "could not parse 'I don't want this private sentence kept' here",
  "bad request { message: my private sentence }",
  "Failing row contains (1, my private sentence, x)",
  'syntax error in tsquery: "privateword"',
];

describe("R4: database errors carry only allowlisted fields", () => {
  it.each(PG)("plain PostgREST object: %s", (message) => {
    const out = redact({ err: { message, code: "22P02", details: null, hint: null } });
    expect(out).toEqual({ err: { name: "DatabaseError", message: "database request failed", code: "22P02" } });
  });

  it("wrapped errors keep the message for callers but never log it", () => {
    const e = databaseError("match_chunks", { message: PG[2]!, code: "57014" }, `match_chunks: ${PG[2]}`);
    expect(e.message).toContain("private sentence");
    expect(redact({ err: new Error("outer", { cause: e }) })).toMatchObject({
      err: { cause: { name: "DatabaseError", code: "57014", operation: "match_chunks" } },
    });
    expect(JSON.stringify(redact({ err: e }))).not.toContain("private");
  });

  it("devDetails still returns the database message outside production only", async () => {
    const failure = { message: "insert exploded", code: "XX000", details: null, hint: null };
    const chain = { select: () => chain, eq: () => chain, maybeSingle: async () => ({ data: null }),
      insert: () => ({ select: () => ({ single: async () => ({ data: null, error: failure }) }) }) };
    m.from.mockReturnValue(chain);
    const call = () => ingest(post("/api/ingest", { documentName: "d", chunks: ["c"] }));
    expect(await (await call()).json()).not.toHaveProperty("details");
    vi.stubEnv("NODE_ENV", "development");
    expect(await (await call()).json()).toMatchObject({ details: "insert exploded" });
    expect(lines.join()).not.toContain("insert exploded");
  });
});

describe("R2: ingest process database failures", () => {
  const id = "22222222-2222-4222-8222-222222222222";
  const staged = [{ id: "s1", chunk_index: 0, content: "c", attempts: 1 }];

  it.each(["writeChunks", "deleteStaged", "countChunks", "updateDocument"])("logs the code when %s fails", async (op) => {
    const gemini = await import("@/lib/gemini");
    vi.mocked(gemini.embedTexts).mockResolvedValue([[1]]);
    Object.assign(m.store, {
      getDocument: vi.fn(async () => ({ id, name: "d", status: "processing", chunk_count: 1, chunks_done: 0 })),
      claimBatch: vi.fn().mockResolvedValueOnce(staged).mockResolvedValue([]),
      writeChunks: vi.fn(async () => {}), deleteStaged: vi.fn(async () => {}), releaseClaims: vi.fn(async () => {}), resetStaged: vi.fn(async () => {}),
      countStaged: vi.fn(async () => 1), countChunks: vi.fn(async () => 0), updateDocument: vi.fn(async () => {}),
    });
    m.store[op]!.mockRejectedValueOnce(
      databaseError(op, { code: "57014" }, `${op}: PRIVATE sentence`)
    );
    await processIngest(post(`/api/ingest/${id}/process`, {}), { params: Promise.resolve({ id }) });
    const logged = records().filter((r) => r.msg === "ingest: database step failed");
    expect(logged).toHaveLength(1);
    expect(logged[0]).toMatchObject({ err: { code: "57014", operation: op } });
    expect(lines.join()).not.toContain("PRIVATE");
  });
});
