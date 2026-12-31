import "server-only";

import type { SupabaseClient } from "@supabase/supabase-js";
import { databaseError } from "@/lib/logger";
import { vectorDocsToRetrievalResults } from "@/lib/vectorDocsToRetrieval";
import { fitContext, type AnswerSource } from "./answer";

type ChunkRow = {
  id: string;
  content: string;
  document_id: string;
  chunk_index: number;
  metadata: Record<string, unknown> | null;
};

/**
 * Turn the chunk ids a client wants cited into prompt sources. The client names chunks; the text comes
 * from the database through the caller's own client, so RLS decides what can be read and nobody can put
 * their own words in as "retrieved context".
 *
 * `n` is the position in the request, which is how the client numbers its source list. An id that is
 * missing (deleted, or another user's: the two look the same) leaves a gap instead of renumbering.
 * A repeated id is used once, at its first place. The schema caps ids at 50, far below PostgREST's silent 1,000-row limit.
 */
export async function loadSources(supabase: SupabaseClient, chunkIds: string[]): Promise<AnswerSource[]> {
  if (!chunkIds.length) return [];
  const { data, error } = await supabase
    .from("chunks")
    .select("id, content, document_id, chunk_index, metadata")
    .in("id", chunkIds);
  if (error) throw databaseError("load answer sources", error, error.message);

  const named = await vectorDocsToRetrievalResults(
    supabase,
    ((data ?? []) as ChunkRow[]).map((row) => ({
      id: row.id,
      text: row.content,
      embedding: [],
      tokens: [],
      metadata: {
        docId: row.document_id,
        docName: typeof row.metadata?.docName === "string" ? row.metadata.docName : undefined,
        chunkIndex: row.chunk_index,
      },
    }))
  );
  const byId = new Map(named.map((r) => [r.id, r]));
  const found = chunkIds.flatMap((id, i) => {
    const key = id.toLowerCase();
    const r = byId.get(key);
    byId.delete(key);
    return r ? [{ n: i + 1, documentName: r.documentName, chunkIndex: r.chunkIndex, content: r.content }] : [];
  });
  return fitContext(found);
}
