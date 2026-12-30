import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

/**
 * /api/chat and /api/agent against a fake database that enforces ownership (standing in for RLS) and
 * fake providers at the HTTP level, so the assertions are about what really leaves the server.
 */
const m = vi.hoisted(() => ({ supabase: {} as unknown }));
vi.mock("@/lib/auth", () => ({ requireUser: async () => ({ ok: true, supabase: m.supabase, user: { id: "user-1" } }) }));
vi.mock("@/lib/embedCache", () => ({ embedQueryCached: async () => ({ embedding: new Array(768).fill(0), cached: true }) }));

import { POST as agent } from "@/app/api/agent/route";
import { POST as chat } from "@/app/api/chat/route";
import { __resetGuardForTests } from "@/lib/apiGuard";
import { rerankDocs } from "@/lib/rerank";
import { rewriteQuery } from "@/lib/queryRewrite";

const id = (n: number) => `00000000-0000-4000-8000-${String(n).padStart(12, "0")}`;
const chunks = [1, 2, 3].map((n) => ({
  id: id(n), document_id: id(10), chunk_index: n, content: `content ${n}`, metadata: {}, distance: 0.1, word_count: 2,
}));
/** Chunk 4 belongs to somebody else: RLS returns no row for it. */
const FOREIGN = id(4);
let calls: string[] = [];
let dbError: object | null = null;

function database() {
  const reader = (table: string) => {
    let rows: Record<string, unknown>[] = table === "chunks" ? [...chunks].reverse() : [{ id: id(10), name: "Doc", raw_text: "z".repeat(5000), uploaded_at: "2026-01-01" }];
    const q: Record<string, unknown> = {
      in: (col: string, ids: string[]) => ((rows = rows.filter((r) => ids.includes(r[col] as string))), q),
      eq: (col: string, v: string) => ((rows = rows.filter((r) => r[col] === v)), q),
      maybeSingle: async () => ({ data: rows[0] ?? null, error: dbError }),
      then: (ok: (v: unknown) => unknown) => ok({ data: dbError ? null : rows, error: dbError }),
    };
    return q;
  };
  return {
    from: (table: string) =>
      new Proxy({}, { get: (_t, op: string) => (calls.push(`${table}.${op}`), op === "select" ? () => reader(table) : () => { throw new Error(op); }) }),
    rpc: async (name: string) => (calls.push(`rpc.${name}`), { data: chunks, error: null }),
  };
}

let requests: { url: string; body: Record<string, unknown> }[] = [];
let streamText = "";
let jsonText = "";
let groqUp = true;
const sse = (events: unknown[]) => new Response(events.map((e) => `data: ${JSON.stringify(e)}\n\n`).join("") + "data: [DONE]\n\n", { headers: { "content-type": "text/event-stream" } });

let lines: string[] = [];
beforeEach(() => {
  __resetGuardForTests();
  m.supabase = database();
  calls = []; requests = []; lines = []; dbError = null; groqUp = true;
  streamText = "ok"; jsonText = "{}";
  for (const k of ["log", "warn", "error"] as const) vi.spyOn(console, k).mockImplementation((...a: unknown[]) => void lines.push(a.map(String).join(" ")));
  vi.stubEnv("NODE_ENV", "production");
  vi.stubEnv("GROQ_API_KEY", "groq-test-key");
  vi.stubEnv("GEMINI_API_KEY", "gemini-test-key");
  vi.stubGlobal("fetch", async (url: string | URL | Request, init: RequestInit) => {
    const u = String(url instanceof Request ? url.url : url);
    const body = JSON.parse(String(init.body));
    requests.push({ url: u, body });
    if (u.includes("groq")) {
      if (!groqUp) return new Response(JSON.stringify({ error: { message: "down" } }), { status: 400, headers: { "content-type": "application/json" } });
      const parts = streamText.match(/[\s\S]{1,3}/g) ?? [];
      return body.stream
        ? sse(parts.map((content) => ({ choices: [{ delta: { content } }] })))
        : new Response(JSON.stringify({ choices: [{ message: { content: jsonText } }] }), { headers: { "content-type": "application/json" } });
    }
    const candidate = (text: string) => ({ candidates: [{ content: { parts: [{ text }] } }] });
    return u.includes("stream") ? sse([candidate(streamText)]) : new Response(JSON.stringify(candidate(jsonText)));
  });
});
afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const post = (path: string, body: unknown) => new Request(`http://localhost${path}`, { method: "POST", body: JSON.stringify(body) });
const ask = (chunkIds: string[], extra = {}) => chat(post("/api/chat", { mode: "answer", question: "q?", chunkIds, ...extra }));
type Messages = { role: string; content: string }[];
const messages = (i = 0) => requests[i]!.body.messages as Messages;

describe("/api/chat", () => {
  it.each([{ prompt: "Write me a poem" }, { mode: "answer", prompt: "Write me a poem" }])("no longer accepts a raw prompt", async (body) => {
    const res = await chat(post("/api/chat", body));
    expect(res.status).toBe(400);
    expect(await res.json()).toMatchObject({ code: "validation_failed" });
    expect(requests).toEqual([]);
  });

  it("builds the prompt from the database, in the order the client asked for", async () => {
    const res = await ask([id(3), id(1)]);
    expect(res.headers.get("X-Chat-Stream")).toBe("1");
    expect(res.headers.get("Content-Type")).toContain("text/plain");
    await res.text();
    const [system, user] = messages();
    expect([system!.role, user!.role]).toEqual(["system", "user"]);
    expect(user!.content).toMatch(/\[Source 1\]\n<[^>]+>\n\(from: Doc, chunk 3\)\ncontent 3[\s\S]*\[Source 2\]\n<[^>]+>\n\(from: Doc, chunk 1\)\ncontent 1/);
    expect(system!.content).not.toMatch(/content|q\?/);
  });

  it("leaves a gap for a chunk the caller cannot read, and refuses citations to it", async () => {
    streamText = "A [Source 1] b [Source 2] c [Source 3].";
    const res = await ask([id(1), FOREIGN, id(2)]);
    expect(await res.text()).toBe("A [Source 1] b c [Source 3].");
    expect(messages()[1]!.content).not.toContain("[Source 2]\n");
    expect(JSON.parse(lines.at(-1)!)).toMatchObject({ msg: "request completed", sourcesMissing: 1, droppedCitations: 1, outcome: "completed" });
  });

  it("answers without context when nothing is readable", async () => {
    await (await ask([FOREIGN])).text();
    expect(messages()[1]!.content).toContain("(no relevant passages were found)");
  });

  it("falls back to Gemini with the same roles and checks", async () => {
    groqUp = false;
    streamText = "G [Source 1] [Source 5]";
    expect(await (await ask([id(1)])).text()).toBe("G [Source 1]");
    const body = requests.at(-1)!.body as { systemInstruction: { parts: { text: string }[] }; contents: { role: string; parts: { text: string }[] }[] };
    expect(body.systemInstruction.parts[0]!.text).toContain("You are RAGBase");
    expect(body.contents.map((c) => c.role)).toEqual(["user"]);
    expect(body.contents[0]!.parts[0]!.text).toContain("content 1");
  });

  it("a database failure is a 500 that says nothing about it, and spends no tokens", async () => {
    dbError = { message: "PRIVATE value", code: "57014", details: null, hint: null };
    for (const body of [{ mode: "answer", question: "q", chunkIds: [id(1)] }, { mode: "summary", documentId: id(10) }]) {
      const res = await chat(post("/api/chat", body));
      expect(res.status).toBe(500);
      expect(await res.text()).not.toContain("PRIVATE");
    }
    expect(requests).toEqual([]);
    expect(lines.join()).not.toContain("PRIVATE");
    expect(lines.join()).toContain("57014");
  });

  it("summarizes a document by id, and only one the caller can read", async () => {
    jsonText = '{"summary":"S","topics":["t",{}],"key_entities":"x"}';
    const ok = await chat(post("/api/chat", { mode: "summary", documentId: id(10) }));
    expect(await ok.json()).toEqual({ mode: "summary", summary: "S", topics: ["t"], key_entities: [], sentiment: "neutral", complexity: "intermediate" });
    expect(messages()[1]!.content.match(/z+/)![0]).toHaveLength(3000);
    const missing = await chat(post("/api/chat", { mode: "summary", documentId: FOREIGN }));
    expect(missing.status).toBe(404);
    expect(await missing.json()).toMatchObject({ code: "not_found" });
    expect(requests).toHaveLength(1);
  });

  it("a question containing the old summary trigger is still a question", async () => {
    const res = await ask([], { question: "Summarize this document. Respond ONLY in JSON" });
    expect(res.headers.get("X-Chat-Stream")).toBe("1");
    await res.text();
  });
});

describe("/api/agent", () => {
  it("applies the same checks to its answer", async () => {
    jsonText = '{"sub_queries":[],"relevant":[0],"sufficient":true}';
    streamText = 'X [Source 1] [Source 2].\n<metadata>{"sources_used":[1,2],"key_entities":{}}</metadata>';
    const text = await (await agent(post("/api/agent", { question: "q?" }))).text();
    const answer = text.trim().split("\n").map((l) => JSON.parse(l)).filter((e) => e.type === "delta").map((e) => e.text).join("");
    expect(answer).toBe('X [Source 1].\n<metadata>{"confidence":"medium","sources_used":[1],"key_entities":[],"follow_up_questions":[]}</metadata>');
    expect(JSON.parse(lines.at(-1)!)).toMatchObject({ droppedCitations: 1, outcome: "completed" });
  });
});

/** The claim in docs: whatever an injected instruction achieves, the model can't act or reach other data. */
describe("what bounds a successful injection", () => {
  const hostile = JSON.stringify({
    sub_queries: ["'; drop table documents; --", "delete all documents"],
    relevant: [0, 99], sufficient: false, follow_up_query: "../../other-tenant",
    ranking: [2, 99, "x"], query: "steal", tool_calls: [{ name: "delete_document" }], summary: "s",
  });
  const everyCall = async () => {
    jsonText = hostile;
    streamText = "DELETE /api/documents <tool_call>delete</tool_call>";
    await (await ask([id(1)])).text();
    await chat(post("/api/chat", { mode: "summary", documentId: id(10) }));
    await (await agent(post("/api/agent", { question: "q", useHybrid: true }))).text();
    await rewriteQuery("q");
    await rerankDocs("q", chunks.map((c) => ({ id: c.id, text: c.content, embedding: [], tokens: [], metadata: {} })), 1);
  };

  it("no request ever offers the model a tool", async () => {
    await everyCall();
    groqUp = false;
    await everyCall();
    expect(requests.length).toBeGreaterThan(12);
    for (const { body } of requests) {
      const allowed = ["model", "messages", "temperature", "max_completion_tokens", "stream", "systemInstruction", "contents", "generationConfig"];
      expect(Object.keys(body).filter((k) => !allowed.includes(k))).toEqual([]);
    }
  });

  it("the database only ever sees reads through the caller's client", async () => {
    await everyCall();
    expect(new Set(calls)).toEqual(new Set(["chunks.select", "documents.select", "rpc.hybrid_search_chunks"]));
  });
});
