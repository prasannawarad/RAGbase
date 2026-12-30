import { beforeEach, describe, expect, it, vi } from "vitest";

/** One recorded PostgREST query: table + the filters applied to it. */
type Query = { table: string; columns: string; head: boolean; calls: Record<string, unknown[][]> };
type Row = Record<string, unknown>;

const state = vi.hoisted(() => ({
  signedIn: true,
  queries: [] as unknown[],
  respond: (_q: unknown): { data?: unknown; count?: number; error?: { message: string; code?: string; details?: string; hint?: string } } => ({}),
}));

vi.mock("@/lib/auth", async () => {
  const { apiError } = await import("@/lib/api/http");
  const from = (table: string) => {
    const q: Query = { table, columns: "", head: false, calls: {} };
    state.queries.push(q);
    const builder: Record<string, unknown> = {
      select: (columns: string, opts?: { head?: boolean }) => {
        q.columns = columns;
        q.head = opts?.head ?? false;
        return builder;
      },
      then: (ok: (v: unknown) => unknown, bad: (e: unknown) => unknown) =>
        Promise.resolve({ data: null, error: null, ...state.respond(q) }).then(ok, bad),
    };
    for (const m of ["order", "limit", "in", "or", "eq", "maybeSingle"]) {
      builder[m] = (...args: unknown[]) => {
        (q.calls[m] ??= []).push(args);
        return builder;
      };
    }
    return builder;
  };
  return {
    requireUser: async () =>
      state.signedIn
        ? { ok: true, supabase: { from }, user: { id: "u1" } }
        : { ok: false, response: apiError(401, "unauthorized", "Authentication required") },
  };
});

import { GET as list } from "@/app/api/documents/route";
import { GET as getOne } from "@/app/api/documents/[id]/route";

const uuid = (n: number) => `123e4567-e89b-42d3-a456-${String(n).padStart(12, "0")}`;
const row = (n: number, over: Row = {}): Row => ({
  id: uuid(n), name: `d${n}`, chunk_count: 2, chunks_done: 2, char_count: 10, word_count: 2, avg_chunk_size: 5,
  pages: null, file_type: "text", status: "indexed", error: null, uploaded_at: "2026-07-01T10:00:00.123456+00:00", ...over,
});
const queries = () => state.queries as Query[];
const get = (qs = "") => list(new Request(`http://localhost/api/documents${qs}`));

function serve(docs: Row[], tables: Partial<Record<"chunks" | "ingest_chunks", Row[]>> = {}, counts = { documents: 120, chunks: 900 }) {
  state.respond = (raw) => {
    const q = raw as Query;
    if (q.head) return { count: counts[q.table as "documents" | "chunks"] };
    if (q.table === "documents") return { data: docs };
    return { data: tables[q.table as "chunks" | "ingest_chunks"] ?? [] };
  };
}

beforeEach(() => {
  state.signedIn = true;
  state.queries = [];
  serve([]);
  vi.spyOn(console, "error").mockImplementation(() => {});
});

describe("GET /api/documents", () => {
  it("requires a session", async () => {
    state.signedIn = false;
    expect((await get()).status).toBe(401);
    expect(queries()).toHaveLength(0);
  });

  it("never selects or returns the full text", async () => {
    serve([row(1)], { chunks: [{ document_id: uuid(1), chunk_index: 0, content: "x".repeat(4000) }] });
    const body = await (await get()).json();
    expect(queries().map((q) => q.columns).join()).not.toMatch(/raw_text|\*/);
    expect(body.documents[0]).not.toHaveProperty("text");
    expect(body.documents[0].preview).toHaveLength(250);
  });

  it("orders by upload time with an id tiebreak and probes one row past the page", async () => {
    serve([row(3), row(2), row(1)]);
    const body = await (await get("?limit=2")).json();
    const q = queries()[0]!;
    expect(q.calls.order).toEqual([["uploaded_at", { ascending: false }], ["id", { ascending: false }]]);
    expect(q.calls.limit).toEqual([[3]]);
    expect(body.documents.map((d: Row) => d.name)).toEqual(["d3", "d2"]);
    expect(body.nextCursor).toBe(`2026-07-01T10:00:00.123456Z_${uuid(2)}`);
  });

  it("has no cursor when the page is exactly full", async () => {
    serve([row(2), row(1)]);
    expect((await (await get("?limit=2")).json()).nextCursor).toBeNull();
  });

  it("resumes strictly after the cursor, keeping microseconds", async () => {
    await get(`?cursor=${encodeURIComponent(`2026-07-01T10:00:00.123456Z_${uuid(2)}`)}`);
    const at = '"2026-07-01T10:00:00.123456Z"';
    expect(queries()[0]!.calls.or).toEqual([[`uploaded_at.lt.${at},and(uploaded_at.eq.${at},id.lt.${uuid(2)})`]]);
  });

  it("returns account-wide totals on the first page only", async () => {
    serve([row(1)]);
    expect(await (await get("?limit=1")).json()).toMatchObject({ totalDocuments: 120, totalChunks: 900 });
    for (const qs of [`?cursor=2026-07-01T10:00:00Z_${uuid(1)}`, "?status=unfinished"]) {
      const body = await (await get(qs)).json();
      expect(body).not.toHaveProperty("totalDocuments");
      expect(body).not.toHaveProperty("totalChunks");
    }
  });

  it("status=unfinished filters to queued and processing documents", async () => {
    await get("?status=unfinished");
    expect(queries()[0]!.calls.in).toEqual([["status", ["queued", "processing"]]]);
  });

  it("builds previews from staged text for documents that aren't embedded yet", async () => {
    serve([row(2, { status: "queued" }), row(1)], {
      ingest_chunks: [
        { document_id: uuid(2), chunk_index: 1, content: "second" },
        { document_id: uuid(2), chunk_index: 0, content: "first" },
      ],
      chunks: [{ document_id: uuid(1), chunk_index: 0, content: "done" }],
    });
    const body = await (await get()).json();
    expect(body.documents.map((d: Row) => d.preview)).toEqual(["first\n\nsecond", "done"]);
    expect(queries().find((q) => q.table === "ingest_chunks")!.calls.in![0]).toEqual(["document_id", [uuid(2)]]);
  });

  it.each([
    "limit=0", "limit=101", "limit=abc", "limit=", "limit=1.5", "status=failed", "cursor=", "cursor=garbage",
    `cursor=2026-07-01_${uuid(1)}`,
    "cursor=2026-07-01T10:00:00Z_not-a-uuid",
    `cursor=2026-07-01T10:00:00Z_${uuid(1)}_x`,
    `cursor=${encodeURIComponent(`2026-07-01T10:00:00Z",id.neq.0,and(x.eq."_${uuid(1)}`)}`,
  ])("rejects ?%s with 400 before querying", async (qs) => {
    const res = await get(`?${qs}`);
    expect(res.status).toBe(400);
    expect((await res.json()).code).toBe("validation_failed");
    expect(queries()).toHaveLength(0);
  });

  it("hides database errors from the response and logs their code, never their message", async () => {
    state.respond = () => ({ error: { message: 'row contains (secret words)', code: "22P02", details: "secret", hint: "" } });
    const res = await get();
    expect(res.status).toBe(500);
    expect(await res.json()).toEqual({ error: "Request failed", code: "internal_error" });
    const logged = JSON.stringify(vi.mocked(console.error).mock.calls);
    expect(logged).toContain("22P02");
    expect(logged).not.toContain("secret");
  });

  it("answers with a request id", async () => {
    expect((await get()).headers.get("x-request-id")).toBeTruthy();
    expect((await getOne(new Request("http://localhost/x"), { params: Promise.resolve({ id: uuid(1) }) })).headers.get("x-request-id")).toBeTruthy();
  });
});

describe("GET /api/documents/:id", () => {
  const one = (id: string) => getOne(new Request("http://localhost/x"), { params: Promise.resolve({ id }) });

  it("returns metadata plus the full text", async () => {
    state.respond = () => ({ data: row(1, { raw_text: "all of it" }) });
    const body = await (await one(uuid(1))).json();
    expect(body.document).toMatchObject({ id: uuid(1), chunks: 2, text: "all of it" });
  });

  it("answers 404 when the document is missing or belongs to someone else (RLS hides it)", async () => {
    state.respond = () => ({ data: null });
    const res = await one(uuid(9));
    expect(res.status).toBe(404);
    expect((await res.json()).code).toBe("not_found");
  });

  it("requires a session and a valid id", async () => {
    expect((await one("nope")).status).toBe(400);
    state.signedIn = false;
    expect((await one(uuid(1))).status).toBe(401);
  });
});
