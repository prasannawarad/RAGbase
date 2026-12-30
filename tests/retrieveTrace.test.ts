import { afterEach, expect, it, vi } from "vitest";

const m = vi.hoisted(() => ({ updates: [] as unknown[] }));
vi.mock("@/lib/auth", () => ({ requireUser: async () => ({ ok: true, supabase: {}, user: { id: "user-1" } }) }));
vi.mock("@/lib/embedCache", () => ({ embedQueryCached: async () => ({ embedding: [1], cached: false }) }));
vi.mock("@/lib/search", async () => {
  const { databaseError } = await import("@/lib/logger");
  const fail = async () => { throw databaseError("match_chunks", { code: "22P02" }, "match_chunks: PRIVATE sentence"); };
  return { vectorSearch: fail, hybridSearchDb: fail };
});
vi.mock("@/lib/observability", () => ({
  startTrace: () => ({ span: () => ({ end() {} }), update: (u: unknown) => void m.updates.push(u) }),
  flushTraces: async () => {},
}));

import { POST } from "@/app/api/retrieve/route";

afterEach(() => vi.restoreAllMocks());

it("a failed search is traced and logged without the error's message", async () => {
  const lines: string[] = [];
  for (const k of ["log", "warn", "error"] as const) vi.spyOn(console, k).mockImplementation((...a: unknown[]) => void lines.push(a.join(" ")));
  const res = await POST(new Request("http://localhost/api/retrieve", { method: "POST", body: JSON.stringify({ query: "q" }) }));
  expect(res.status).toBe(500);
  expect(m.updates).toEqual([{ output: { error: "Error" } }]);
  expect(lines.join() + (await res.text())).not.toContain("PRIVATE");
});
