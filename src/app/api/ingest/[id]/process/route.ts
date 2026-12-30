import { NextResponse } from "next/server";
import { guardRequest, guardUser } from "@/lib/apiGuard";
import { apiError, validate, withRoute } from "@/lib/api/http";
import { reportError } from "@/lib/errorReporting";
import { addLogFields, logger, setLogUser } from "@/lib/logger";
import { documentIdParamSchema } from "@/lib/api/schemas";
import { requireUser } from "@/lib/auth";
import { bumpUserCacheVersion } from "@/lib/cache";
import { embedTexts } from "@/lib/gemini";
import { mockEmbeddingsForTexts } from "@/lib/embedFallback";
import { processDocument, type IngestStore } from "@/lib/ingestWorker";
import { supabaseIngestStore } from "@/lib/ingestStore";

// Embedding retries can wait on Gemini's rate limit; leave headroom beyond the worker's 20s budget.
export const maxDuration = 60;

/**
 * Real embeddings only, by default. The old ingest path silently stored mock vectors when Gemini
 * failed, which corrupts retrieval permanently (they survive until a full reembed). The worker
 * retries and then marks the document failed instead. Set ALLOW_MOCK_EMBEDDINGS=true to opt back
 * into the mock fallback for offline demos.
 */
async function embedForIngest(texts: string[]): Promise<number[][]> {
  try {
    return await embedTexts(texts);
  } catch (e) {
    if (process.env.ALLOW_MOCK_EMBEDDINGS === "true") {
      logger.warn("embedding fallback: storing MOCK vectors (ALLOW_MOCK_EMBEDDINGS)", {
        degraded: true,
        embeddingSource: "mock-fallback",
        count: texts.length,
        err: e,
      });
      addLogFields({ degraded: true });
      return mockEmbeddingsForTexts(texts);
    }
    // The worker turns this into a retry or a failed document, so report it here or never.
    void reportError("ingest embedding failed", e, { count: texts.length });
    throw e;
  }
}

/**
 * The worker catches errors from the store and turns them into a retry or a failed document, so
 * log each one where it happens. `reported` stops the ones it re-throws being logged twice.
 */
function logFailures(store: IngestStore, reported: WeakSet<object>): IngestStore {
  const wrapped = Object.entries(store).map(([operation, fn]) => [
    operation,
    (...args: unknown[]) =>
      (fn as (...a: unknown[]) => Promise<unknown>)(...args).catch((e) => {
        if (typeof e === "object" && e) reported.add(e);
        void reportError("ingest: database step failed", e, { operation });
        throw e;
      }),
  ]);
  return Object.fromEntries(wrapped) as IngestStore;
}

/**
 * POST /api/ingest/:id/process[?retry=1]
 * Advances ingestion of one document by up to ~20s of work and reports progress. Idempotent and
 * safe to call concurrently or repeatedly: the client calls it until status is indexed | failed.
 */
async function processIngest(req: Request, context: { params: Promise<{ id: string }> }) {
  const blocked = await guardRequest(req, { name: "ingest-process", limit: 120 });
  if (blocked) return blocked;
  const auth = await requireUser(req);
  if (!auth.ok) return auth.response;
  const { supabase, user } = auth;
  setLogUser(user.id);
  const perUser = await guardUser(user.id, { name: "ingest-process", limit: 60 });
  if (perUser) return perUser;

  const params = validate(documentIdParamSchema, await context.params);
  if (!params.ok) return params.response;

  const reported = new WeakSet<object>();
  try {
    const retry = new URL(req.url).searchParams.get("retry") === "1";
    const result = await processDocument(logFailures(supabaseIngestStore(supabase, user.id), reported), params.data.id, {
      embed: embedForIngest,
      retry,
    });
    if (!result) return apiError(404, "not_found", "Document not found");
    addLogFields({ documentId: params.data.id, ingestStatus: result.status, chunksDone: result.chunksDone });
    // result.error is not logged: it can be provider text. The cause was logged where it was thrown.
    if (result.status === "failed") logger.warn("ingestion failed");
    else if (result.retrying) logger.warn("ingestion step failed, will retry");
    if (result.status === "indexed") await bumpUserCacheVersion(user.id);
    return NextResponse.json(result);
  } catch (e) {
    if (!(typeof e === "object" && e && reported.has(e))) void reportError("ingestion step failed", e);
    return apiError(500, "internal_error", "Ingestion step failed");
  }
}

export const POST = withRoute("/api/ingest/[id]/process", processIngest);
