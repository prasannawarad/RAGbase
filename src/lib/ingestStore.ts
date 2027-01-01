import "server-only";

import type { SupabaseClient } from "@supabase/supabase-js";
import { createHash } from "node:crypto";
import { toVectorParam } from "@/lib/search";
import { databaseError } from "@/lib/logger";
import type { ChunkWrite, DocRow, IngestStore, StagedChunk } from "@/lib/ingestWorker";

/** Stable identity of a document's text, used to make re-uploads idempotent per user. */
export function contentHash(chunks: string[]): string {
  return createHash("sha256").update(joinChunks(chunks)).digest("hex");
}

const CHUNK_SEPARATOR = "\n\n";
const STAGE_INSERT_BATCH = 500;

/** The document text stored for a list of chunks. `splitRawText` is the inverse. */
export const joinChunks = (chunks: string[]) => chunks.join(CHUNK_SEPARATOR);

/**
 * The chunks a document was uploaded with, or null when the text can't tell. The app's chunker breaks at
 * newlines, so its chunks never contain the separator; a chunk that does changes the count.
 */
export function splitRawText(rawText: string | null, chunkCount: number): string[] | null {
  const chunks = rawText?.split(CHUNK_SEPARATOR) ?? [];
  return chunks.length === chunkCount ? chunks : null;
}

/** Write chunk text to staging. Rows already there are left alone, so an upload and a retry can overlap. */
export async function stageChunks(
  supabase: SupabaseClient,
  userId: string,
  documentId: string,
  chunks: { chunk_index: number; content: string }[]
): Promise<void> {
  for (let i = 0; i < chunks.length; i += STAGE_INSERT_BATCH) {
    const rows = chunks.slice(i, i + STAGE_INSERT_BATCH).map((c) => ({ ...c, document_id: documentId, user_id: userId }));
    const { error } = await supabase
      .from("ingest_chunks")
      .upsert(rows, { onConflict: "document_id,chunk_index", ignoreDuplicates: true });
    if (error) throw databaseError("stage chunks", error, error.message);
  }
}

/** Every chunk_index a document has in a table. Pages, because PostgREST cuts responses at 1,000 rows. */
async function chunkIndexes(supabase: SupabaseClient, table: "chunks" | "ingest_chunks", documentId: string) {
  const found = new Set<number>();
  for (let last = -1; ; ) {
    const { data, error } = await supabase
      .from(table)
      .select("chunk_index")
      .eq("document_id", documentId)
      .gt("chunk_index", last)
      .order("chunk_index", { ascending: true });
    if (error) throw databaseError("list chunk indexes", error, error.message);
    if (!data?.length) return found;
    for (const row of data as { chunk_index: number }[]) found.add((last = row.chunk_index));
  }
}

/** Supabase-backed store. `supabase` must be the user-scoped client so RLS applies. */
export function supabaseIngestStore(supabase: SupabaseClient, userId: string): IngestStore {
  const fail = (what: string, error: { message: string; code?: string } | null) => {
    if (error) throw databaseError(what, error, `${what}: ${error.message}`);
  };

  return {
    async getDocument(id) {
      const { data, error } = await supabase
        .from("documents")
        .select("id, name, status, chunk_count, chunks_done, error, updated_at")
        .eq("id", id)
        .maybeSingle();
      fail("get document", error);
      return (data as DocRow | null) ?? null;
    },

    async claimBatch(documentId, limit) {
      const { data, error } = await supabase.rpc("claim_ingest_batch", {
        p_document_id: documentId,
        p_limit: limit,
      });
      fail("claim_ingest_batch", error);
      return ((data ?? []) as StagedChunk[]).sort((a, b) => a.chunk_index - b.chunk_index);
    },

    async writeChunks(doc: DocRow, rows: ChunkWrite[]) {
      const { error } = await supabase.from("chunks").upsert(
        rows.map((r) => ({
          user_id: userId,
          document_id: doc.id,
          chunk_index: r.chunk_index,
          content: r.content,
          embedding: toVectorParam(r.embedding),
          word_count: r.content.split(/\s+/).filter(Boolean).length,
          metadata: { docName: doc.name, docId: doc.id },
        })),
        { onConflict: "document_id,chunk_index" }
      );
      fail("write chunks", error);
    },

    async deleteStaged(ids) {
      const { error } = await supabase.from("ingest_chunks").delete().in("id", ids);
      fail("delete staged", error);
    },

    async releaseClaims(ids) {
      const { error } = await supabase.from("ingest_chunks").update({ claimed_at: null }).in("id", ids);
      fail("release claims", error);
    },

    async resetStaged(documentId) {
      const { error } = await supabase
        .from("ingest_chunks")
        .update({ attempts: 0, claimed_at: null })
        .eq("document_id", documentId);
      fail("reset staged", error);
    },

    async countStaged(documentId) {
      const { count, error } = await supabase
        .from("ingest_chunks")
        .select("id", { count: "exact", head: true })
        .eq("document_id", documentId);
      fail("count staged", error);
      return count ?? 0;
    },

    async countChunks(documentId) {
      const { count, error } = await supabase
        .from("chunks")
        .select("id", { count: "exact", head: true })
        .eq("document_id", documentId);
      fail("count chunks", error);
      return count ?? 0;
    },

    async updateDocument(id, patch, opts) {
      const query = supabase
        .from("documents")
        .update({ ...patch, updated_at: new Date().toISOString() })
        .eq("id", id);
      const { error } = await (opts?.unlessIndexed ? query.neq("status", "indexed") : query);
      fail("update document", error);
    },

    async restageMissing(doc) {
      const stored = await chunkIndexes(supabase, "chunks", doc.id);
      const staged = await chunkIndexes(supabase, "ingest_chunks", doc.id);
      const missing = Array.from({ length: doc.chunk_count }, (_, i) => i).filter((i) => !stored.has(i) && !staged.has(i));
      if (!missing.length) return true;

      const { data, error } = await supabase.from("documents").select("raw_text").eq("id", doc.id).maybeSingle();
      fail("load document text", error);
      const chunks = splitRawText((data as { raw_text: string | null } | null)?.raw_text ?? null, doc.chunk_count);
      if (!chunks) return false;
      await stageChunks(supabase, userId, doc.id, missing.map((i) => ({ chunk_index: i, content: chunks[i]! })));
      return true;
    },
  };
}
