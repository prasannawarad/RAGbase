import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const m = vi.hoisted(() => ({
  requireUser: vi.fn(),
  embedTexts: vi.fn(),
  cacheGet: vi.fn(),
  cacheSet: vi.fn(),
  search: vi.fn(),
  groq: vi.fn(),
}));

vi.mock("@/lib/auth", () => ({ requireUser: m.requireUser }));
vi.mock("@/lib/gemini", () => ({
  EMBEDDING_DIMS: 768,
  EMBEDDING_MODEL: "gemini-embedding-001",
  GEMINI_TEXT_MODEL: "gemini-x",
  embedTexts: m.embedTexts,
  generateText: vi.fn(),
  openGeminiChatTextStream: vi.fn(),
}));
vi.mock("@/lib/groq", () => ({
  groqModelName: () => "groq-x",
  generateText: m.groq,
  openGroqChatTextStream: vi.fn(),
}));
vi.mock("@/lib/vectorDocsToRetrieval", () => ({
  vectorDocsToRetrievalResults: async (_db: unknown, docs: { id: string }[]) => docs.map(({ id }) => ({ id })),
}));
vi.mock("@/lib/cache", () => ({
  cacheGet: m.cacheGet,
  cacheSet: m.cacheSet,
  getUserCacheVersion: vi.fn(async () => 0),
  bumpUserCacheVersion: vi.fn(),
}));
vi.mock("@/lib/search", () => ({ vectorSearch: m.search, hybridSearchDb: m.search }));

import { GET as health } from "@/app/api/health/route";
import { POST as retrieve } from "@/app/api/retrieve/route";
import { withRoute } from "@/lib/api/http";
import { __resetGuardForTests, guardLlmBudget } from "@/lib/apiGuard";

const post = (path: string, body: unknown, headers: Record<string, string> = {}) =>
  new Request(`http://localhost${path}`, { method: "POST", body: JSON.stringify(body), headers });
const vec = new Array(768).fill(0.1);
let lines: string[] = [];

beforeEach(() => {
  vi.clearAllMocks();
  __resetGuardForTests();
  lines = [];
  for (const k of ["log", "warn", "error"] as const) {
    vi.spyOn(console, k).mockImplementation((...a: unknown[]) => void lines.push(a.map(String).join(" ")));
  }
  vi.stubEnv("NODE_ENV", "production");
  vi.stubEnv("ALLOWED_ORIGINS", "");
  m.requireUser.mockResolvedValue({ ok: true, supabase: {}, user: { id: "user-1", email: "a@b.co" } });
  m.cacheGet.mockResolvedValue(null);
  m.search.mockResolvedValue([]);
});
afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const records = () => lines.map((l) => JSON.parse(l));

describe("request logging", () => {
  it("returns x-request-id and logs one completion line with route, status, duration and user", async () => {
    m.embedTexts.mockResolvedValue([vec]);
    const res = await retrieve(post("/api/retrieve", { query: "very private text" }, { "x-request-id": "trace-abc-123" }));
    expect(res.headers.get("x-request-id")).toBe("trace-abc-123");
    const done = records().filter((r) => r.msg === "request completed");
    expect(done).toHaveLength(1);
    expect(done[0]).toMatchObject({
      route: "/api/retrieve", method: "POST", status: 200, userId: "user-1", requestId: "trace-abc-123",
    });
    expect(typeof done[0].durationMs).toBe("number");
    expect(lines.join()).not.toContain("very private text");
    expect(lines.join()).not.toContain("a@b.co");
  });

  it("logs blocked requests too", async () => {
    m.requireUser.mockResolvedValue({ ok: false, response: Response.json({ error: "no", code: "unauthorized" }, { status: 401 }) });
    const res = await retrieve(post("/api/retrieve", { query: "x" }));
    expect(res.headers.get("x-request-id")).toBeTruthy();
    expect(records().at(-1)).toMatchObject({ status: 401, requestId: res.headers.get("x-request-id") });
  });

  it("turns an unexpected throw into the JSON error contract", async () => {
    m.requireUser.mockRejectedValue(new Error('exploded on "a private sentence"'));
    const res = await retrieve(post("/api/retrieve", { query: "x" }));
    expect(res.status).toBe(500);
    expect(await res.json()).toEqual({ error: "Internal server error", code: "internal_error" });
    expect(res.headers.get("x-request-id")).toBeTruthy();
    expect(lines.join()).not.toContain("private sentence");
  });
});

describe("mock embedding fallback is loud", () => {
  it("/api/retrieve: fallback is flagged, warned and never cached", async () => {
    m.embedTexts.mockRejectedValue(new Error("quota"));
    const res = await retrieve(post("/api/retrieve", { query: "secret question" }));
    expect(res.status).toBe(200);
    expect(await res.json()).toMatchObject({ degraded: true, embeddingSource: "mock-fallback", results: [] });
    expect(m.search.mock.calls[0]![1]).toHaveLength(768); // the search ran, with the mock vector
    expect(m.cacheSet).not.toHaveBeenCalled();
    expect(records().some((r) => r.level === "warn" && r.degraded === true)).toBe(true);
    expect(records().at(-1)).toMatchObject({ msg: "request completed", degraded: true });
    expect(lines.join()).not.toContain("secret question");
  });

  it("/api/retrieve: healthy miss and cache hit both report gemini; flags are not stored", async () => {
    m.embedTexts.mockResolvedValue([vec]);
    const miss = await (await retrieve(post("/api/retrieve", { query: "q" }))).json();
    expect(miss).toMatchObject({ degraded: false, embeddingSource: "gemini" });
    const stored = m.cacheSet.mock.calls.find((c) => String(c[0]).startsWith("ret:"))![1];
    expect(stored).toEqual({ results: [] });
    m.cacheGet.mockResolvedValue(stored);
    const hit = await retrieve(post("/api/retrieve", { query: "q" }));
    expect(hit.headers.get("x-cache")).toBe("HIT");
    expect(await hit.json()).toMatchObject({ degraded: false, embeddingSource: "gemini" });
  });
});

describe("/api/retrieve: rewrite and rerank have a daily LLM budget", () => {
  const docs = Array.from({ length: 6 }, (_, i) => ({ id: `d${i}`, text: `t${i}`, metadata: {} }));
  const ask = async (options: object, headers?: Record<string, string>) =>
    (await retrieve(post("/api/retrieve", { query: "q", topK: 2, ...options }, headers))).json();
  const ids = (body: { results: { id: string }[] }) => body.results.map((x) => x.id);
  const unitsLeft = async () => {
    let n = 0;
    while (!(await guardLlmBudget("user-1", "search"))) n++;
    return n;
  };

  beforeEach(() => {
    vi.stubEnv("DAILY_CHAT_LIMIT", "3");
    m.embedTexts.mockResolvedValue([vec]);
    m.search.mockImplementation(async (...args: unknown[]) => docs.slice(0, args.find((a) => typeof a === "number") as number));
    m.groq.mockImplementation(async (prompt: unknown) =>
      JSON.stringify(prompt).includes("reranker") ? '{"ranking":[5,4,3,2,1,0]}' : '{"query":"better q"}'
    );
  });

  it.each([
    ["rewrite", { rewrite: true }, 2],
    ["rerank", { rerank: true }, 2],
    ["both, one unit per request", { rewrite: true, rerank: true }, 2],
    ["neither", {}, 3],
  ])("%s", async (_name, options, left) => {
    expect(await ask(options)).toMatchObject({ llmBudgetSpent: false });
    expect(await unitsLeft()).toBe(left);
  });

  it("does both steps while there is budget", async () => {
    const body = await ask({ rewrite: true, rerank: true });
    expect(ids(body)).toEqual(["d5", "d4"]);
    expect(body.rewrittenQuery).toBe("better q");
  });

  it("when it is spent: no LLM call, plain search results, an honest flag, nothing cached", async () => {
    await unitsLeft();
    const res = await retrieve(post("/api/retrieve", { query: "q", topK: 2, rewrite: true, rerank: true }));
    expect(res.status).toBe(200);
    const body = await res.json();
    expect(ids(body)).toEqual(["d0", "d1"]);
    expect(body).toMatchObject({ llmBudgetSpent: true, degraded: false });
    expect(body).not.toHaveProperty("rewrittenQuery");
    expect(m.groq).not.toHaveBeenCalled();
    // Cached under "reranked", the plain order would outlive the budget reset.
    expect(m.cacheSet.mock.calls.filter((c) => String(c[0]).startsWith("ret:"))).toEqual([]);
    expect(records().at(-1)).toMatchObject({ msg: "request completed", llmBudgetSpent: true });
  });

  it("never takes from the budget for answers", async () => {
    for (let i = 0; i < 5; i++) await ask({ rewrite: true, rerank: true });
    let answers = 0;
    while (!(await guardLlmBudget("user-1", "answer"))) answers++;
    expect(answers).toBe(3);
  });

  it("a plain search is unaffected by a spent budget", async () => {
    await unitsLeft();
    expect(await ask({})).toMatchObject({ llmBudgetSpent: false });
  });

  it("a cache hit costs nothing and still has the reranked results", async () => {
    m.cacheGet.mockResolvedValue({ results: [{ id: "cached" }] });
    await unitsLeft();
    const body = await ask({ rerank: true });
    expect(body).toMatchObject({ results: [{ id: "cached" }], llmBudgetSpent: false });
    expect(m.groq).not.toHaveBeenCalled();
  });
});

describe("GET /api/health", () => {
  const req = (q = "") => new Request(`http://localhost/api/health${q}`);
  const configured = () => {
    vi.stubEnv("SUPABASE_URL", "https://proj.supabase.co");
    vi.stubEnv("NEXT_PUBLIC_SUPABASE_ANON_KEY", "anon-key-value");
  };
  const db = (status: number, body: unknown) => vi.fn(async () => new Response(JSON.stringify(body), { status }));

  it("liveness is unauthenticated, touches nothing and reveals nothing", async () => {
    const f = vi.fn();
    vi.stubGlobal("fetch", f);
    const res = await health(req());
    expect(res.status).toBe(200);
    expect(await res.json()).toEqual({ status: "ok" });
    expect(res.headers.get("cache-control")).toBe("no-store");
    expect(f).not.toHaveBeenCalled();
    expect(m.requireUser).not.toHaveBeenCalled();
    expect(lines).toHaveLength(0);
  });

  it.each([
    ["success", 200, []],
    ["permission denied by Postgres", 401, { code: "42501" }],
  ])("readiness: DB reachable on %s", async (_n, status, body) => {
    configured();
    vi.stubEnv("GROQ_API_KEY", "gsk_supersecretvalue");
    vi.stubGlobal("fetch", db(status, body));
    const res = await health(req("?deep=1"));
    const text = await res.text();
    expect(res.status).toBe(200);
    expect(JSON.parse(text).checks).toEqual({
      database: "ok", redis: "not_configured", llm: "configured", tracing: "not_configured", errorReporting: "not_configured",
    });
    for (const leak of ["gsk_", "anon-key", "proj.supabase"]) expect(text).not.toContain(leak);
  });

  it.each([
    ["connection error", 503, { code: "PGRST002" }],
    ["paused project", 540, {}],
    ["rejected API key (DB never reached)", 401, { message: "Invalid API key" }],
    ["schema not migrated", 404, { code: "PGRST205" }],
  ])("readiness: 503 on %s", async (_n, status, body) => {
    configured();
    vi.stubGlobal("fetch", db(status, body));
    const res = await health(req("?deep=1"));
    expect(res.status).toBe(503);
    expect(await res.json()).toMatchObject({ code: "unavailable", checks: { database: "unreachable" } });
  });

  it("readiness: 503 on network failure or timeout, and when not configured", async () => {
    configured();
    vi.stubGlobal("fetch", vi.fn(async () => { throw new DOMException("t", "TimeoutError"); }));
    expect((await health(req("?deep=1"))).status).toBe(503);
    vi.stubEnv("SUPABASE_URL", "");
    vi.stubEnv("NEXT_PUBLIC_SUPABASE_URL", "");
    expect((await (await health(req("?deep=1"))).json()).checks.database).toBe("not_configured");
  });

  it("readiness is rate limited", async () => {
    let last = 0;
    for (let i = 0; i < 12; i++) last = (await health(req("?deep=1"))).status;
    expect(last).toBe(429);
    expect((await health(req())).status).toBe(200);
  });
});

describe("tester findings", () => {
  it("M3: a 200 that is not a PostgREST row array is not a healthy database", async () => {
    vi.stubEnv("SUPABASE_URL", "https://proj.supabase.co");
    vi.stubEnv("NEXT_PUBLIC_SUPABASE_ANON_KEY", "anon-key-value");
    vi.stubGlobal("fetch", vi.fn(async () => new Response("<html>parked</html>", { status: 200 })));
    expect((await health(new Request("http://localhost/api/health?deep=1"))).status).toBe(503);
  });

  it("M8: withRoute tags responses whose headers are immutable", async () => {
    const res = await withRoute("/r", async () => Response.redirect("http://localhost/x", 302))(
      new Request("http://localhost/r")
    );
    expect(res.status).toBe(302);
    expect(res.headers.get("location")).toBe("http://localhost/x");
    expect(res.headers.get("x-request-id")).toBeTruthy();
  });
});
