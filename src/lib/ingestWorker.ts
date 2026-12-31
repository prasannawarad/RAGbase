/**
 * Resumable ingestion worker (Stage 4). Pure orchestration over an `IngestStore`, so the
 * retry / lease / failure behaviour is unit-testable without a database (see tests/ingestWorker.test.ts)
 * and the same code can later be driven by a queue instead of the browser.
 *
 * Flow per call:  claim a small batch -> embed -> write real chunk rows -> delete staging rows,
 * repeating until the staging table is empty or the time budget is spent.
 *
 * Failure rules (the part that matters):
 *  - Embedding fails  -> release the claims so they can be retried; after MAX_ATTEMPTS the
 *    document is marked 'failed' with a plain reason, see ingestErrors.ts (staged text is kept so it can be retried).
 *  - Worker dies mid-batch -> the lease expires and another call re-claims the rows.
 *  - Writes are upserts keyed (document_id, chunk_index), so re-processing never duplicates.
 *  - No claimable rows but rows still staged -> another worker holds them; report 'processing'.
 *  - Nothing staged but chunks missing -> never 'indexed'. The upload is still being staged, so report
 *    'processing'; without progress for STAGING_GRACE_MS it died, so mark it 'failed'. A retry rebuilds
 *    the missing chunks from the document's stored text.
 */

import { ingestErrorMessage } from "./ingestErrors";

export type DocStatus = "queued" | "processing" | "indexed" | "failed";

export type DocRow = {
  id: string;
  name: string;
  status: DocStatus;
  chunk_count: number;
  chunks_done: number;
  error: string | null;
  updated_at: string;
};

export type StagedChunk = { id: string; chunk_index: number; content: string; attempts: number };
export type ChunkWrite = { chunk_index: number; content: string; embedding: number[] };

export interface IngestStore {
  getDocument(id: string): Promise<DocRow | null>;
  claimBatch(documentId: string, limit: number): Promise<StagedChunk[]>;
  /** Upsert real chunk rows (idempotent on document_id + chunk_index). */
  writeChunks(doc: DocRow, rows: ChunkWrite[]): Promise<void>;
  deleteStaged(ids: string[]): Promise<void>;
  /** Give claimed rows back (claimed_at = null) so the next call can retry them. */
  releaseClaims(ids: string[]): Promise<void>;
  /** Reset attempts/claims for a failed document so it can run again. */
  resetStaged(documentId: string): Promise<void>;
  countStaged(documentId: string): Promise<number>;
  countChunks(documentId: string): Promise<number>;
  /** `unlessIndexed`: a slow worker must not undo a document that another one has finished. */
  updateDocument(
    id: string,
    patch: Partial<Pick<DocRow, "status" | "chunks_done" | "error">>,
    opts?: { unlessIndexed?: boolean }
  ): Promise<void>;
  /** Stage any chunk that is neither stored nor staged, from the document's text. False if one can't be rebuilt. */
  restageMissing(doc: DocRow): Promise<boolean>;
}

export type ProcessResult = {
  status: DocStatus;
  chunksDone: number;
  chunkCount: number;
  error?: string;
  /** True when this call hit an embedding error but will be retried (not yet failed). */
  retrying?: boolean;
};

export type WorkerOptions = {
  embed: (texts: string[]) => Promise<number[][]>;
  batchSize?: number;
  maxAttempts?: number;
  budgetMs?: number;
  retry?: boolean;
  now?: () => number;
};

export const INGEST_BATCH_SIZE = 8;
export const INGEST_MAX_ATTEMPTS = 3;
export const INGEST_BUDGET_MS = 20_000;
/** Longer than any upload request can run, so an upload still being staged is never declared dead. */
export const STAGING_GRACE_MS = 120_000;

export const INTERRUPTED_ERROR = "the upload was interrupted before all of its text was saved";
export const UNREPAIRABLE_ERROR = "part of its text was never saved; remove it and upload the file again";

/**
 * The status to show for a document row. Rows marked 'indexed' with chunks missing (possible before the
 * worker checked the count) are shown as failed, which gives the user the Retry that repairs them.
 */
export function visibleStatus(row: {
  status: string | null;
  chunk_count: number | null;
  chunks_done: number | null;
  error: string | null;
}): { status: string; error: string | null } {
  const status = row.status ?? "indexed";
  if (status === "indexed" && (row.chunks_done ?? 0) < (row.chunk_count ?? 0)) {
    return { status: "failed", error: INTERRUPTED_ERROR };
  }
  return { status, error: row.error };
}

const result = (doc: Pick<DocRow, "chunk_count">, status: DocStatus, done: number, extra: Partial<ProcessResult> = {}): ProcessResult => ({
  status,
  chunksDone: done,
  chunkCount: doc.chunk_count,
  ...extra,
});

/** Returns null when the document does not exist (or is not visible to this user). */
export async function processDocument(
  store: IngestStore,
  documentId: string,
  opts: WorkerOptions
): Promise<ProcessResult | null> {
  const batchSize = opts.batchSize ?? INGEST_BATCH_SIZE;
  const maxAttempts = opts.maxAttempts ?? INGEST_MAX_ATTEMPTS;
  const budgetMs = opts.budgetMs ?? INGEST_BUDGET_MS;
  const now = opts.now ?? Date.now;
  const started = now();

  let doc = await store.getDocument(documentId);
  if (!doc) return null;

  let failure = doc.status === "failed" ? (doc.error ?? "Ingestion failed") : null;
  if (doc.status === "indexed") {
    const done = await store.countChunks(doc.id);
    if (done >= doc.chunk_count) {
      if (doc.chunks_done !== done) await store.updateDocument(doc.id, { chunks_done: done });
      return result(doc, "indexed", done);
    }
    doc = { ...doc, chunks_done: done };
    failure = INTERRUPTED_ERROR;
  }

  if (failure !== null) {
    if (!opts.retry) return result(doc, "failed", doc.chunks_done, { error: failure });
    await store.resetStaged(doc.id);
    // The user may remove the document while it is being rebuilt. That is "not found", not a document
    // that cannot be repaired (its text reads as empty) or a database error (its rows are refused).
    let rebuilt: boolean;
    try {
      rebuilt = await store.restageMissing(doc);
    } catch (e) {
      if (!(await store.getDocument(doc.id))) return null;
      throw e;
    }
    if (!rebuilt) {
      if (!(await store.getDocument(doc.id))) return null;
      await store.updateDocument(doc.id, { status: "failed", error: UNREPAIRABLE_ERROR });
      return result(doc, "failed", doc.chunks_done, { error: UNREPAIRABLE_ERROR });
    }
    await store.updateDocument(doc.id, { status: "processing", error: null });
  } else if (doc.status === "queued") {
    await store.updateDocument(doc.id, { status: "processing" }, { unlessIndexed: true });
  }

  while (now() - started < budgetMs) {
    const batch = await store.claimBatch(doc.id, batchSize);

    if (batch.length === 0) {
      // Nothing claimable. Count staged rows first: a worker writes its chunks before it deletes their
      // staged rows, so a finished document can never be counted as incomplete here.
      const staged = await store.countStaged(doc.id);
      const done = await store.countChunks(doc.id);
      if (staged > 0) return result(doc, "processing", done); // another worker holds them
      if (done >= doc.chunk_count) {
        await store.updateDocument(doc.id, { status: "indexed", chunks_done: done, error: null });
        return result(doc, "indexed", done);
      }
      const latest = await store.getDocument(doc.id);
      if (!latest) return null; // deleted meanwhile
      if (now() - Date.parse(latest.updated_at) > STAGING_GRACE_MS) {
        const patch = { status: "failed", error: INTERRUPTED_ERROR, chunks_done: done } as const;
        await store.updateDocument(doc.id, patch, { unlessIndexed: true });
        return result(doc, "failed", done, { error: INTERRUPTED_ERROR });
      }
      return result(doc, "processing", done);
    }

    const ids = batch.map((b) => b.id);
    try {
      const embeddings = await opts.embed(batch.map((b) => b.content));
      if (embeddings.length !== batch.length) throw new Error("Embedding count mismatch");
      await store.writeChunks(
        doc,
        batch.map((b, i) => ({ chunk_index: b.chunk_index, content: b.content, embedding: embeddings[i]! }))
      );
      await store.deleteStaged(ids);
      await store.updateDocument(doc.id, { chunks_done: await store.countChunks(doc.id) }, { unlessIndexed: true });
    } catch (e) {
      if (!(await store.getDocument(doc.id))) return null; // removed while this batch was in flight
      const message = ingestErrorMessage(e);
      const done = await store.countChunks(doc.id);
      if (Math.max(...batch.map((b) => b.attempts)) >= maxAttempts) {
        await store.updateDocument(doc.id, { status: "failed", error: message, chunks_done: done }, { unlessIndexed: true });
        return result(doc, "failed", done, { error: message });
      }
      await store.releaseClaims(ids);
      return result(doc, "processing", done, { retrying: true, error: message });
    }
  }

  // Time budget spent with work remaining: the caller simply calls again.
  return result(doc, "processing", await store.countChunks(doc.id));
}
