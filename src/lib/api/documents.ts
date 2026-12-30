import type { PostgrestError, SupabaseClient } from "@supabase/supabase-js";
import { encodeDocumentCursor, LIMITS, type DocumentsQuery } from "@/lib/api/schemas";
import { databaseError } from "@/lib/logger";

/** Read queries behind GET /api/documents and GET /api/documents/:id. RLS scopes every one to the caller. */

const PREVIEW_CHARS = 250;
const META_COLUMNS =
  "id, name, chunk_count, chunks_done, char_count, word_count, avg_chunk_size, pages, file_type, status, error, uploaded_at";

type MetaRow = {
  id: string;
  name: string;
  chunk_count: number | null;
  chunks_done: number | null;
  char_count: number | null;
  word_count: number | null;
  avg_chunk_size: number | null;
  pages: number | null;
  file_type: string | null;
  status: string | null;
  error: string | null;
  uploaded_at: string;
};

export type DocumentMeta = ReturnType<typeof toMeta>;
export type DocumentListItem = DocumentMeta & { preview: string };
export type DocumentPage = {
  documents: DocumentListItem[];
  /** Pass back as `?cursor=` for the next page; null on the last one. */
  nextCursor: string | null;
  /** Account-wide counts. Only on the unfiltered first page: later pages don't need to recount. */
  totalDocuments?: number;
  totalChunks?: number;
};

function toMeta(row: MetaRow) {
  return {
    id: row.id,
    name: row.name,
    chunks: row.chunk_count ?? 0,
    charCount: row.char_count ?? 0,
    wordCount: row.word_count ?? 0,
    avgChunkSize: row.avg_chunk_size ?? 0,
    pages: row.pages,
    fileType: row.file_type ?? "text",
    status: row.status ?? "indexed",
    chunksDone: row.chunks_done ?? 0,
    error: row.error,
    uploadedAt: new Date(row.uploaded_at).toLocaleString(),
  };
}

/** `databaseError` keeps Postgres' message (which can quote user data) out of the logs; only its code is logged. */
function unwrap<T>(operation: string, { data, error }: { data: T; error: PostgrestError | null }): T {
  if (error) throw databaseError(operation, error, error.message);
  return data;
}

/**
 * The start of each document's text, read from its first two chunks: raw_text is those chunks joined, and
 * PostgREST can't select a substring, so this avoids pulling megabytes to show 250 characters. Documents
 * that aren't fully embedded may still have those chunks in staging.
 */
async function loadPreviews(supabase: SupabaseClient, rows: MetaRow[]): Promise<Map<string, string>> {
  const firstChunks = async (table: "chunks" | "ingest_chunks", ids: string[]) =>
    ids.length
      ? (unwrap(
          "load document previews",
          await supabase.from(table).select("document_id, chunk_index, content").in("document_id", ids).in("chunk_index", [0, 1])
        ) as { document_id: string; chunk_index: number; content: string }[])
      : [];
  const [done, staged] = await Promise.all([
    firstChunks("chunks", rows.map((r) => r.id)),
    firstChunks("ingest_chunks", rows.filter((r) => r.status && r.status !== "indexed").map((r) => r.id)),
  ]);

  const parts = new Map<string, string[]>();
  for (const c of [...staged, ...done]) {
    const p = parts.get(c.document_id) ?? [];
    p[c.chunk_index] = c.content;
    parts.set(c.document_id, p);
  }
  return new Map([...parts].map(([id, p]) => [id, p.filter(Boolean).join("\n\n").slice(0, PREVIEW_CHARS)]));
}

export async function listDocuments(
  supabase: SupabaseClient,
  { limit = LIMITS.documentsPageDefault, cursor, status }: DocumentsQuery
): Promise<DocumentPage> {
  // id breaks ties, so documents uploaded at the same instant are never skipped or repeated across pages.
  let query = supabase
    .from("documents")
    .select(META_COLUMNS)
    .order("uploaded_at", { ascending: false })
    .order("id", { ascending: false })
    .limit(limit + 1); // one extra row tells us whether there is a next page
  if (status === "unfinished") query = query.in("status", ["queued", "processing"]);
  if (cursor) {
    const [uploadedAt, id] = cursor.split("_");
    const at = `"${uploadedAt}"`; // quoted: ':' and '.' are reserved inside or=()
    query = query.or(`uploaded_at.lt.${at},and(uploaded_at.eq.${at},id.lt.${id})`);
  }
  const wantTotals = !cursor && !status;
  const count = async (table: "documents" | "chunks") => {
    const { count: n, error } = await supabase.from(table).select("id", { count: "exact", head: true });
    if (error) throw databaseError(`count ${table}`, error, error.message);
    return n ?? 0;
  };

  const [found, totalDocuments, totalChunks] = await Promise.all([
    query.then((r) => unwrap("list documents", r) as MetaRow[]),
    wantTotals ? count("documents") : undefined,
    wantTotals ? count("chunks") : undefined,
  ]);
  const rows = found.slice(0, limit);
  const previews = await loadPreviews(supabase, rows);
  return {
    documents: rows.map((r) => ({ ...toMeta(r), preview: previews.get(r.id) ?? "" })),
    nextCursor: found.length > limit ? encodeDocumentCursor(rows[rows.length - 1]!) : null,
    ...(wantTotals ? { totalDocuments, totalChunks } : {}),
  };
}

export async function getDocument(
  supabase: SupabaseClient,
  id: string
): Promise<(DocumentMeta & { text: string }) | null> {
  const row = unwrap(
    "load document",
    await supabase.from("documents").select(`${META_COLUMNS}, raw_text`).eq("id", id).maybeSingle()
  ) as (MetaRow & { raw_text: string | null }) | null;
  return row && { ...toMeta(row), text: row.raw_text ?? "" };
}
