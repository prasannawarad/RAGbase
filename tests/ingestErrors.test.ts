import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const store = vi.hoisted(() => ({ current: {} as Record<string, unknown> }));
vi.mock("@/lib/ingestStore", () => ({ supabaseIngestStore: () => store.current }));
vi.mock("@/lib/auth", () => ({ requireUser: async () => ({ ok: true, user: { id: "user-1" }, supabase: {} }) }));
vi.mock("@/lib/cache", () => ({ bumpUserCacheVersion: vi.fn() }));

import { POST } from "@/app/api/ingest/[id]/process/route";
import { __resetGuardForTests } from "@/lib/apiGuard";
import { databaseError } from "@/lib/logger";

const ID = "5b0c8a3e-6d0f-4c0e-9f8e-2f3b8a1c9d10";
const KEY = "AIzaSyD-FAKE-key-0123456789abcdefghijkl";
const RAW = `Quota exceeded for metric: generativelanguage.googleapis.com/embed_content, see https://ai.google.dev/quota?key=${KEY} PRIVATE SENTENCE`;

const QUOTA = "the embedding service has reached its rate limit or quota";
const UNAVAILABLE = "the embedding service is not available right now";
const SETUP = "the embedding service is not set up correctly on this server";
const OTHER = "something went wrong while indexing it";

let lines: string[] = [];
let doc: Record<string, unknown>;
let attempts: number;
let released: number;

beforeEach(() => {
  __resetGuardForTests();
  lines = [];
  for (const k of ["log", "warn", "error"] as const) {
    vi.spyOn(console, k).mockImplementation((...a: unknown[]) => void lines.push(a.map(String).join(" ")));
  }
  vi.stubEnv("NODE_ENV", "production"); // JSON log lines
  vi.stubEnv("GEMINI_API_KEY", KEY);
  vi.stubEnv("ALLOW_MOCK_EMBEDDINGS", "");
  doc = { id: ID, name: "a.txt", status: "processing", chunk_count: 1, chunks_done: 0, error: null, updated_at: new Date().toISOString() };
  attempts = 3;
  released = 0;
  store.current = {
    getDocument: async () => ({ ...doc }),
    claimBatch: async () => [{ id: "s1", chunk_index: 0, content: "PRIVATE SENTENCE", attempts }],
    writeChunks: async () => {},
    deleteStaged: async () => {},
    releaseClaims: async () => void released++,
    countStaged: async () => 1,
    countChunks: async () => 0,
    updateDocument: async (_id: string, patch: object) => void Object.assign(doc, patch),
  };
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const provider = (status: number, code: string, message = RAW) =>
  vi.stubGlobal("fetch", vi.fn(async () => Response.json({ error: { message, status: code } }, { status })));

async function run() {
  vi.useFakeTimers({ toFake: ["setTimeout"] }); // the embedder waits between its own 429 retries
  const done = POST(new Request(`http://localhost/api/ingest/${ID}/process`, { method: "POST" }), { params: Promise.resolve({ id: ID }) });
  await vi.runAllTimersAsync();
  return (await done).json();
}

const CASES: [string, () => void, string][] = [
  ["429", () => provider(429, "RESOURCE_EXHAUSTED"), QUOTA],
  ["a quota code with another status", () => provider(403, "RESOURCE_EXHAUSTED"), QUOTA],
  ["500", () => provider(500, "INTERNAL"), UNAVAILABLE],
  ["503", () => provider(503, "UNAVAILABLE"), UNAVAILABLE],
  ["no connection", () => vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError(`fetch failed ${RAW}`); })), UNAVAILABLE],
  ["an HTML error page", () => vi.stubGlobal("fetch", vi.fn(async () => new Response(`<html>${RAW}`, { status: 502 }))), UNAVAILABLE],
  ["no key", () => vi.stubEnv("GEMINI_API_KEY", ""), SETUP],
  ["a wrong key", () => provider(400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key."), SETUP],
  ["a key without access", () => provider(403, "PERMISSION_DENIED"), SETUP],
  ["401", () => provider(401, "UNAUTHENTICATED"), SETUP],
  ["a refused request", () => provider(400, "INVALID_ARGUMENT"), OTHER],
  ["vectors of the wrong size", () => vi.stubGlobal("fetch", vi.fn(async () => Response.json({ embedding: { values: [1, 2] } }))), OTHER],
  ["a database error", () => {
    vi.stubGlobal("fetch", vi.fn(async () => Response.json({ embedding: { values: Array(768).fill(0.1) } })));
    store.current.writeChunks = async () => { throw databaseError("write chunks", { code: "23514", message: RAW }, RAW); };
  }, OTHER],
];

describe("what a failed document says", () => {
  it.each(CASES)("%s: a plain message is stored and returned, the details go to the log", async (_name, arrange, expected) => {
    arrange();
    const body = await run();
    expect(body).toMatchObject({ status: "failed", error: expected });
    expect(doc).toMatchObject({ status: "failed", error: expected });
    expect(JSON.stringify([body, doc])).not.toMatch(/https?:|googleapis|AIza|PRIVATE/);

    const logged = lines.map((l) => JSON.parse(l)).filter((r) => r.level === "error");
    expect(logged).toHaveLength(1);
    expect(logged[0].err).toBeTruthy();
    expect(lines.join()).not.toMatch(/PRIVATE|AIza/);
  });

  it.each(CASES)("%s: before the last attempt it is retried, with the same message", async (_name, arrange, expected) => {
    attempts = 2;
    arrange();
    expect(await run()).toMatchObject({ status: "processing", retrying: true, error: expected });
    expect(doc).toMatchObject({ status: "processing", error: null });
    expect(released).toBe(1);
  });
});

it("the log says what went wrong: status, code and model", async () => {
  provider(429, "RESOURCE_EXHAUSTED");
  await run();
  const { err } = lines.map((l) => JSON.parse(l)).find((r) => r.level === "error");
  expect(err).toMatchObject({ provider: "gemini", model: "gemini-embedding-001", status: 429, code: "RESOURCE_EXHAUSTED" });
});
