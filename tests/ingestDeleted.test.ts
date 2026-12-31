/** POST /api/ingest when the chunks can't be stored, because the document was deleted meanwhile or for another reason. */
import { afterEach, beforeEach, expect, it, vi } from "vitest";

const m = vi.hoisted(() => ({ from: vi.fn() }));
vi.mock("@/lib/auth", () => ({ requireUser: async () => ({ ok: true, supabase: { from: m.from }, user: { id: "user-1" } }) }));

import { POST as ingest } from "@/app/api/ingest/route";
import { __resetGuardForTests } from "@/lib/apiGuard";

const PRIVATE = "my salary is 90000";
const doc = { id: "d1", name: "n", uploaded_at: "2026-01-01T00:00:00Z", status: "queued" };

function database(removed: { data: unknown; error: unknown }) {
  m.from.mockImplementation((table: string) => {
    let op = "select";
    const q: Record<string, unknown> = new Proxy({}, {
      get(_t, key: string) {
        if (key === "then") {
          const result =
            table === "ingest_chunks" ? { data: null, error: { code: "23503", message: PRIVATE, details: PRIVATE, hint: null } }
            : op === "insert" ? { data: doc, error: null }
            : op === "delete" ? removed
            : { data: null, error: null };
          return (ok: (v: unknown) => unknown) => ok(result);
        }
        return () => (["insert", "delete"].includes(key) && (op = key), q);
      },
    });
    return q;
  });
}

let lines: string[] = [];
beforeEach(() => {
  __resetGuardForTests();
  lines = [];
  for (const k of ["log", "warn", "error"] as const) vi.spyOn(console, k).mockImplementation((...a: unknown[]) => void lines.push(a.map(String).join(" ")));
  vi.stubEnv("NODE_ENV", "production");
});
afterEach(() => {
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});
const upload = () => ingest(new Request("http://localhost/api/ingest", { method: "POST", body: JSON.stringify({ documentName: "n", chunks: ["c"] }) }));

it("404 when the document was deleted during its upload, and no error is reported", async () => {
  database({ data: [], error: null });
  const res = await upload();
  expect(res.status).toBe(404);
  expect(await res.json()).toMatchObject({ code: "not_found" });
  expect(lines.map((l) => JSON.parse(l)).filter((r) => r.level === "error")).toEqual([]);
});

it.each([
  ["the document is still there", { data: [{ id: "d1" }], error: null }],
  ["the cleanup fails too", { data: null, error: { code: "57014", message: PRIVATE, details: null, hint: null } }],
])("500 when %s", async (_name, removed) => {
  database(removed);
  const res = await upload();
  expect(res.status).toBe(500);
  expect(await res.text()).not.toContain(PRIVATE);
  expect(lines.join()).toContain("staging chunks failed");
  expect(lines.join()).not.toContain(PRIVATE);
});
