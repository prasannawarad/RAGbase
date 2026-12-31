import { afterEach, beforeEach, expect, it, vi } from "vitest";

/** The client's stream and search readers against the real route handlers; only providers and storage are faked. */
const m = vi.hoisted(() => ({ embed: vi.fn(), generate: vi.fn(), geminiText: vi.fn(), search: vi.fn(), groqStream: vi.fn() }));

vi.mock("@/lib/auth", () => ({ requireUser: async () => ({ ok: true, supabase: {}, user: { id: "user-1" } }) }));
vi.mock("@/lib/groq", () => ({
  groqModelName: () => "groq-m",
  generateText: m.generate,
  openGroqChatTextStream: m.groqStream,
}));
vi.mock("@/lib/gemini", async (original) => ({ ...(await original<typeof import("@/lib/gemini")>()), embedTexts: m.embed, generateText: m.geminiText }));
vi.mock("@/lib/vectorDocsToRetrieval", () => ({
  vectorDocsToRetrievalResults: async (_db: unknown, docs: unknown[]) => docs.map(() => ({ id: "c", documentId: "d", documentName: "d", chunkIndex: 0, content: "text", contentSnippet: "" })),
}));
vi.mock("@/lib/llmSecurity/sources", () => ({
  loadSources: async (_db: unknown, ids: string[]) => ids.map((_id, i) => ({ n: i + 1, documentName: "d", chunkIndex: 0, content: "text" })),
}));
vi.mock("@/lib/api/documents", async (original) => ({
  ...(await original<typeof import("@/lib/api/documents")>()),
  getDocument: async () => ({ text: "Zebras are striped." }),
}));
vi.mock("@/lib/search", () => ({ vectorSearch: async () => [], hybridSearchDb: m.search }));

import { POST as agent } from "@/app/api/agent/route";
import { POST as chat } from "@/app/api/chat/route";
import { POST as retrieve } from "@/app/api/retrieve/route";
import { __resetGuardForTests } from "@/lib/apiGuard";
import { consumeAgentResponse, consumeRagChatResponse, fetchSummary } from "@/lib/client/chat";
import { fetchRetrieve } from "@/lib/client/retrieve";

const routes: Record<string, (req: Request) => Promise<Response>> = {
  "/api/agent": agent,
  "/api/chat": chat,
  "/api/retrieve": retrieve,
};

/** Emits `text`, then ends normally or breaks. */
const answer = (text: string, breaks: boolean) => {
  let sent = false;
  return new ReadableStream<Uint8Array>({
    pull(c) {
      if (!sent) return void ((sent = true), c.enqueue(new TextEncoder().encode(text)));
      if (breaks) c.error(new Error("provider connection reset"));
      else c.close();
    },
  });
};

beforeEach(() => {
  __resetGuardForTests();
  for (const k of ["log", "warn", "error"] as const) vi.spyOn(console, k).mockImplementation(() => {});
  vi.stubGlobal("fetch", (path: string, init: RequestInit) => routes[path]!(new Request(`http://localhost${path}`, init)));
  m.search.mockResolvedValue([]);
  m.generate.mockResolvedValue('{"queries":["q"]}');
  m.embed.mockResolvedValue([new Array(768).fill(0.1)]);
});
afterEach(() => {
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

const askAgent = () =>
  consumeAgentResponse({ question: "q", topK: 3, useHybrid: true, history: [] }, { step() {}, context() {}, delta() {} });
const askChat = () => consumeRagChatResponse({ question: "q", chunkIds: ["11111111-1111-4111-8111-111111111111"], history: [] }, () => {});

it.each([
  ["agent", askAgent],
  ["chat", askChat],
])("%s: a provider that breaks mid-answer is shown as interrupted, a complete answer is not", async (_, ask) => {
  m.search.mockResolvedValue([{}]);
  m.groqStream.mockResolvedValue(answer("Half an ans", true));
  const cut = await ask();
  expect(cut.interrupted).toBe(true);
  expect(cut.raw).toContain("Half an ans");

  m.groqStream.mockResolvedValue(answer("A whole answer.", false));
  expect((await ask()).interrupted).toBe(false);
});

it("search is degraded exactly when the route used mock embeddings", async () => {
  const search = () => fetchRetrieve({ query: "q", topK: 3, useHybrid: true });
  expect(await search()).toEqual({ results: [], error: null, degraded: false, llmBudgetSpent: false });
  m.embed.mockRejectedValue(new Error("quota"));
  expect(await search()).toEqual({ results: [], error: null, degraded: true, llmBudgetSpent: false });
});

it("a summary no model could write is an error, a written one is a summary", async () => {
  m.generate.mockRejectedValue(new Error("quota"));
  m.geminiText.mockRejectedValue(new Error("quota"));
  await expect(fetchSummary("11111111-1111-4111-8111-111111111111")).rejects.toThrow("the AI models did not answer");
  m.generate.mockResolvedValue('{"summary":"About zebras.","topics":["zebras"],"key_entities":[],"sentiment":"neutral","complexity":"basic"}');
  expect(await fetchSummary("11111111-1111-4111-8111-111111111111")).toMatchObject({ summary: "About zebras.", complexity: "basic" });
});
