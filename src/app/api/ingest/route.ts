import { NextResponse } from "next/server";
import { apiError, devDetails, parseBody, withRoute } from "@/lib/api/http";
import { reportError } from "@/lib/errorReporting";
import { addLogFields, setLogUser } from "@/lib/logger";
import { ingestSchema, LIMITS } from "@/lib/api/schemas";
import { requireUser } from "@/lib/auth";
import { guardDailyBudget, guardRequest, guardUser } from "@/lib/apiGuard";
import { contentHash, joinChunks, stageChunks } from "@/lib/ingestStore";
import { visibleStatus } from "@/lib/ingestWorker";

type DocRow = {
  id: string;
  name: string;
  raw_text: string | null;
  chunk_count: number;
  chunks_done: number;
  char_count: number | null;
  word_count: number | null;
  avg_chunk_size: number | null;
  pages: number | null;
  file_type: string | null;
  status: string | null;
  error: string | null;
  uploaded_at: string;
};

const DOC_COLUMNS =
  "id, name, raw_text, chunk_count, chunks_done, char_count, word_count, avg_chunk_size, pages, file_type, status, error, uploaded_at";

function toClientDocument(row: DocRow) {
  return {
    id: row.id,
    name: row.name,
    text: row.raw_text ?? "",
    chunks: row.chunk_count,
    chunksDone: row.chunks_done,
    charCount: row.char_count ?? 0,
    wordCount: row.word_count ?? 0,
    avgChunkSize: row.avg_chunk_size ?? 0,
    pages: row.pages,
    fileType: row.file_type ?? "text",
    status: visibleStatus(row).status,
    uploadedAt: new Date(row.uploaded_at).toLocaleString(),
  };
}

/**
 * Stage 4: ingestion is a two-step, resumable pipeline.
 *   POST /api/ingest              validate + dedup + store the chunk TEXT (fast, no embedding)  -> 202
 *   POST /api/ingest/:id/process  embed in small batches until the document is 'indexed'
 *
 * Re-uploading identical text is a no-op: the existing document is returned (200, duplicate: true),
 * so no embedding quota is spent twice.
 */
async function ingest(req: Request) {
  // Writes rows — keep it low.
  const blocked = await guardRequest(req, { name: "ingest", limit: 10 });
  if (blocked) return blocked;
  const auth = await requireUser(req);
  if (!auth.ok) return auth.response;
  const { supabase, user } = auth;
  setLogUser(user.id);
  const perUser =
    (await guardUser(user.id, { name: "ingest", limit: 10 })) ??
    (await guardDailyBudget(user.id, "ingest", 100));
  if (perUser) return perUser;

  const parsed = await parseBody(req, ingestSchema, LIMITS.bodyBytesIngest);
  if (!parsed.ok) return parsed.response;
  const { documentName, chunks, pages = null } = parsed.data;
  const fileType = parsed.data.fileType ?? "text";

  const hash = contentHash(chunks);

  const findExisting = async () => {
    const { data } = await supabase
      .from("documents")
      .select(DOC_COLUMNS)
      .eq("user_id", user.id)
      .eq("content_hash", hash)
      .maybeSingle();
    return (data as DocRow | null) ?? null;
  };

  const existing = await findExisting();
  if (existing) {
    return NextResponse.json({ document: toClientDocument(existing), duplicate: true });
  }

  const rawText = joinChunks(chunks);
  const avgChunkSize = Math.round(chunks.reduce((acc, c) => acc + c.length, 0) / chunks.length);

  const { data: inserted, error } = await supabase
    .from("documents")
    .insert({
      user_id: user.id,
      name: documentName,
      raw_text: rawText,
      char_count: rawText.length,
      word_count: rawText.split(/\s+/).filter(Boolean).length,
      chunk_count: chunks.length,
      chunks_done: 0,
      avg_chunk_size: avgChunkSize,
      pages,
      file_type: fileType,
      status: "queued",
      content_hash: hash,
    })
    .select(DOC_COLUMNS)
    .single();

  if (error || !inserted) {
    // Two identical uploads racing past the check above: the unique index decides, return the winner.
    if (error?.code === "23505") {
      const winner = await findExisting();
      if (winner) return NextResponse.json({ document: toClientDocument(winner), duplicate: true });
    }
    void reportError("ingest: document insert failed", error);
    return apiError(500, "internal_error", "Failed to create document", devDetails(error?.message));
  }

  const docId = (inserted as DocRow).id;
  addLogFields({ documentId: docId, chunkCount: chunks.length });

  try {
    await stageChunks(supabase, user.id, docId, chunks.map((content, chunk_index) => ({ chunk_index, content })));
  } catch (e) {
    // Cascade removes any staging rows already written. If this fails too, or the process dies before it,
    // /process marks the document failed and Retry rebuilds the missing chunks.
    const { data: removed, error: cleanupError } = await supabase.from("documents").delete().eq("id", docId).select("id");
    // Nothing left to remove: the user deleted the document while it was uploading, which is why staging failed.
    if (!cleanupError && !removed?.length) return apiError(404, "not_found", "The document was deleted before its upload finished");
    void reportError("ingest: staging chunks failed", e);
    if (cleanupError) void reportError("ingest: removing the half-queued document failed", cleanupError);
    return apiError(500, "internal_error", "Failed to queue chunks", devDetails(e instanceof Error ? e.message : undefined));
  }

  return NextResponse.json({ document: toClientDocument(inserted as DocRow), duplicate: false }, { status: 202 });
}

export const POST = withRoute("/api/ingest", ingest);
