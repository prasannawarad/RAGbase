/**
 * Postgres error text can quote user data. The documents routes must hand database failures to the logger
 * as `databaseError`, which keeps only the code and operation. Each case fails if a site throws a plain
 * Error (or the Supabase error itself) instead.
 */
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const m = vi.hoisted(() => ({ requireUser: vi.fn() }));
vi.mock("@/lib/auth", () => ({ requireUser: m.requireUser }));
vi.mock("@/lib/cache", () => ({ bumpUserCacheVersion: vi.fn() }));

import { DELETE as deleteAll, GET as list } from "@/app/api/documents/route";
import { DELETE as deleteOne, GET as getOne } from "@/app/api/documents/[id]/route";
import { GET as chunks } from "@/app/api/documents/[id]/chunks/route";
import { __resetGuardForTests } from "@/lib/apiGuard";

const PRIVATE = "my salary is 90000";
const error = { code: "23514", message: `Failing row contains (${PRIVATE})`, details: PRIVATE, hint: null };
const id = "d1000000-0000-4000-8000-000000000001";

/** A PostgREST query builder that accepts any chain and resolves to `result(table)`. */
function supabase(result: (table: string, head: boolean) => object) {
  return {
    from(table: string) {
      let head = false;
      const builder: Record<string, unknown> = new Proxy(
        {},
        {
          get(_target, prop) {
            if (prop === "then") return (resolve: (v: unknown) => unknown) => resolve(result(table, head));
            return (...args: unknown[]) => {
              if (prop === "select" && (args[1] as { head?: boolean } | undefined)?.head) head = true;
              return builder;
            };
          },
        }
      );
      return builder;
    },
  };
}

const failing = () => ({ data: null, count: null, error });
const row = { id, name: "a", status: "indexed", chunk_count: 1, chunks_done: 1, uploaded_at: "2026-01-01T00:00:00Z" };

let lines: string[] = [];
beforeEach(() => {
  __resetGuardForTests();
  lines = [];
  for (const k of ["log", "warn", "error"] as const) {
    vi.spyOn(console, k).mockImplementation((...a: unknown[]) => void lines.push(a.map(String).join(" ")));
  }
  vi.stubEnv("NODE_ENV", "production");
});
afterEach(() => {
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

const params = { params: Promise.resolve({ id }) };
const request = (method = "GET", path = "") => new Request(`http://localhost/api/documents${path}`, { method });

type Case = [name: string, client: ReturnType<typeof supabase>, call: () => Promise<Response>, operation: string];
const cases: Case[] = [
  ["list", supabase(failing), () => list(request()), "list documents"],
  [
    "list: account totals",
    supabase((_t, head) => (head ? failing() : { data: [], error: null })),
    () => list(request()),
    "count ",
  ],
  [
    "list: previews",
    supabase((table, head) =>
      head ? { count: 1, error: null } : table === "documents" ? { data: [row], error: null } : failing()
    ),
    () => list(request()),
    "load document previews",
  ],
  ["delete all", supabase(failing), () => deleteAll(request("DELETE")), "delete all documents"],
  ["read one", supabase(failing), () => getOne(request("GET", `/${id}`), params), "load document"],
  ["delete one", supabase(failing), () => deleteOne(request("DELETE", `/${id}`), params), "delete document"],
  [
    "chunks: second page",
    // The first response holds one of two rows, so the route asks for more, and that request fails.
    (() => {
      let requests = 0;
      return supabase((table) =>
        table !== "chunks" ? { data: row, error: null }
          : requests++ === 0
            ? { data: [{ id, content: "a", document_id: id, chunk_index: 0, word_count: 1, metadata: null }], count: 2, error: null }
            : failing()
      );
    })(),
    () => chunks(request("GET", `/${id}/chunks`), params),
    "load chunks",
  ],
  ["chunks", supabase(failing), () => chunks(request("GET", `/${id}/chunks`), params), "load chunks"],
];

describe("documents routes log database failures without their text", () => {
  it.each(cases)("%s", async (_name, client, call, operation) => {
    m.requireUser.mockResolvedValue({ ok: true, supabase: client, user: { id: "user-1" } });
    const res = await call();
    expect(res.status).toBe(500);
    const logged = lines.join("\n");
    expect(logged).not.toContain(PRIVATE);
    expect(logged).not.toContain("Failing row");
    const record = lines.map((l) => JSON.parse(l)).find((r) => r.err);
    expect(record.err).toMatchObject({ name: "DatabaseError", code: "23514" });
    expect(record.err.operation).toContain(operation);
    expect(await res.text()).not.toContain(PRIVATE);
  });
});
