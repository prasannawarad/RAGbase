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
import { processDocument } from "@/lib/ingestWorker";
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

  try {
    const retry = new URL(req.url).searchParams.get("retry") === "1";
    const store = supabaseIngestStore(supabase, user.id);
    const writeChunks: typeof store.writeChunks = (doc, rows) =>
      store.writeChunks(doc, rows).catch((e) => {
        void reportError("ingest: writing chunks failed", e);
        throw e;
      });
    const result = await processDocument({ ...store, writeChunks }, params.data.id, {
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
    void reportError("ingestion step failed", e);
    return apiError(500, "internal_error", "Ingestion step failed");
  }
}

export const POST = withRoute("/api/ingest/[id]/process", processIngest);
