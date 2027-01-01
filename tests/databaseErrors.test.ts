import { createServer } from "node:net";
import type { AddressInfo } from "node:net";
import { createClient, type SupabaseClient } from "@supabase/supabase-js";
import { describe, expect, it } from "vitest";
import { supabaseIngestStore } from "@/lib/ingestStore";
import type { DocRow } from "@/lib/ingestWorker";
import { databaseError, serializeError } from "@/lib/logger";
import { hybridSearchDb, vectorSearch } from "@/lib/search";

const PRIVATE = "PRIVATE sentence";
const vector = Array.from({ length: 768 }, () => 0.1);
const doc = { id: "d", name: "n" } as DocRow;

/** Any query chain, resolving to a Postgres error that quotes user text. */
function failingClient(): SupabaseClient {
  const result = { data: null, count: null, error: { message: `Failing row contains (${PRIVATE})`, code: "23514", details: PRIVATE, hint: null } };
  const chain: unknown = new Proxy(() => {}, {
    get: (_t, key) => (key === "then" ? (ok: (v: unknown) => void) => ok(result) : () => chain),
  });
  return chain as SupabaseClient;
}

const store = supabaseIngestStore(failingClient(), "u");
const calls: [string, () => Promise<unknown>][] = [
  ["get document", () => store.getDocument("d")],
  ["claim_ingest_batch", () => store.claimBatch("d", 1)],
  ["write chunks", () => store.writeChunks(doc, [{ chunk_index: 0, content: PRIVATE, embedding: vector }])],
  ["delete staged", () => store.deleteStaged(["s"])],
  ["release claims", () => store.releaseClaims(["s"])],
  ["reset staged", () => store.resetStaged("d")],
  ["count staged", () => store.countStaged("d")],
  ["count chunks", () => store.countChunks("d")],
  ["update document", () => store.updateDocument("d", { status: "failed" })],
  ["match_chunks", () => vectorSearch(failingClient(), vector)],
  ["hybrid_search_chunks", () => hybridSearchDb(failingClient(), PRIVATE, vector, 5)],
];

describe("database failures throw databaseError, so user text cannot reach a log", () => {
  it.each(calls)("%s", async (operation, call) => {
    const error = await call().then(() => null, (e: unknown) => e);
    expect(serializeError(error)).toEqual({
      name: "DatabaseError", message: "database request failed", code: "23514", operation,
    });
  });
});

describe("an unreachable database is logged with a safe reason", () => {
  /** The error supabase-js really returns, both raw and wrapped. */
  async function logged(url: string, signal?: AbortSignal) {
    const query = createClient(url, "anon").rpc("match_chunks", { q: PRIVATE });
    const { error } = await (signal ? query.abortSignal(signal) : query);
    expect(error).not.toBeNull();
    const views = [serializeError(error), serializeError(databaseError("op", error, `op: ${error!.message}`))];
    for (const view of views) {
      expect(view.message).toBe("database request failed");
      expect(JSON.stringify(view)).not.toMatch(/fetch failed|127\.0\.0\.1|invalid|PRIVATE/);
    }
    return views.map((v) => v.reason);
  }
  async function listen(onConnection: (s: import("node:net").Socket) => void) {
    const server = createServer(onConnection);
    await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
    return { server, url: `http://127.0.0.1:${(server.address() as AddressInfo).port}` };
  }

  it("connection refused", async () => {
    const { server, url } = await listen(() => {});
    await new Promise((r) => server.close(r));
    expect(await logged(url)).toEqual(["ECONNREFUSED", "ECONNREFUSED"]);
  });

  it("unknown host", async () => {
    for (const reason of await logged("http://nothing.invalid")) expect(reason).toMatch(/^(ENOTFOUND|EAI_AGAIN)$/);
  });

  it("timeout", async () => {
    const { server, url } = await listen(() => {});
    expect(await logged(url, AbortSignal.timeout(50))).toEqual(["timeout", "timeout"]);
    server.close();
  });

  it("dropped connection", async () => {
    const { server, url } = await listen((s) => s.destroy());
    for (const reason of await logged(url)) expect(reason).toMatch(/^(UND_ERR_SOCKET|ECONNRESET)$/);
    server.close();
  });

  it.each([
    ["Postgres error quoting a code", { message: "row (ECONNREFUSED)", code: "23514", details: "", hint: "" }],
    ["unknown code-like text", { message: "TypeError: fetch failed (EPRIVATE)", code: "", details: "", hint: "" }],
    ["user text with the word timeout", { message: "my timeout diary", code: "", details: "", hint: "" }],
  ])("no reason for: %s", (_name, error) => {
    expect(serializeError(error)).not.toHaveProperty("reason");
  });
});
