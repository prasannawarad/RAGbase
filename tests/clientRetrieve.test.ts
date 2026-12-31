import { afterEach, describe, expect, it, vi } from "vitest";
import { fetchRetrieve } from "@/lib/client/retrieve";

afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});
const respond = (status: number, body: unknown) =>
  vi.stubGlobal("fetch", async () => new Response(JSON.stringify(body), { status }));
const search = () => fetchRetrieve({ query: "q", topK: 5, useHybrid: true });

describe("fetchRetrieve: degraded embeddings", () => {
  it.each([
    [{ results: [] }, false],
    [{ results: [], degraded: false, embeddingSource: "gemini" }, false],
    [{ results: [], degraded: true, embeddingSource: "mock-fallback" }, true],
  ])("%j -> degraded %s", async (body, degraded) => {
    respond(200, body);
    expect(await search()).toEqual({ results: [], error: null, degraded, llmBudgetSpent: false });
  });

  it("is not degraded when the request itself failed", async () => {
    vi.spyOn(console, "error").mockImplementation(() => {});
    respond(500, { error: "Request failed", code: "internal_error" });
    expect(await search()).toEqual({ results: [], error: "Request failed", degraded: false, llmBudgetSpent: false });
  });
});

describe("fetchRetrieve: daily AI limit", () => {
  it.each([
    [{ results: [], llmBudgetSpent: true }, true],
    [{ results: [], llmBudgetSpent: false }, false],
    [{ results: [] }, false], // an older server
  ])("%j -> llmBudgetSpent %s", async (body, llmBudgetSpent) => {
    respond(200, body);
    expect(await search()).toMatchObject({ error: null, llmBudgetSpent });
  });
});
