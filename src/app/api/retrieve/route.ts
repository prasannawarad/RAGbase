import { NextResponse } from "next/server";
import { hybridSearchDb, vectorSearch } from "@/lib/search";
import { vectorDocsToRetrievalResults } from "@/lib/vectorDocsToRetrieval";
import { embedQueryCached } from "@/lib/embedCache";
import { cacheGet, cacheSet, getUserCacheVersion } from "@/lib/cache";
import {
  RETRIEVAL_TTL_SECONDS,
  retrievalCacheKey,
  wantsFreshResults,
  type CachedRetrieval,
} from "@/lib/retrievalCache";
import { mockEmbeddingsForTexts } from "@/lib/embedFallback";
import { requireUser } from "@/lib/auth";
import { startTrace, flushTraces } from "@/lib/observability";
import { rewriteQuery } from "@/lib/queryRewrite";
import { rerankDocs, rerankCandidateCount } from "@/lib/rerank";
import { guardLlmBudget, guardRequest, guardUser } from "@/lib/apiGuard";
import { apiError, parseBody, withRoute } from "@/lib/api/http";
import { reportError } from "@/lib/errorReporting";
import { addLogFields, logger, setLogUser } from "@/lib/logger";
import { retrieveSchema } from "@/lib/api/schemas";

async function retrieve(req: Request) {
  const blocked = await guardRequest(req, { name: "retrieve", limit: 30 });
  if (blocked) return blocked;
  const auth = await requireUser(req);
  if (!auth.ok) return auth.response;
  const { supabase, user } = auth;
  setLogUser(user.id);
  const perUser = await guardUser(user.id, { name: "retrieve", limit: 30 });
  if (perUser) return perUser;

  const parsed = await parseBody(req, retrieveSchema);
  if (!parsed.ok) return parsed.response;
  const { query } = parsed.data;
  const topK = parsed.data.topK ?? 5;
  const useHybrid = parsed.data.useHybrid ?? false;
  let useRerank = parsed.data.rerank ?? false;
  let useRewrite = parsed.data.rewrite ?? false;
  const filterDocumentId = parsed.data.filterDocumentId ?? null;

  // Cache lookup comes before tracing/embedding/LLM work: a hit costs two Redis reads.
  const fresh = wantsFreshResults(req);
  const cacheKey = retrievalCacheKey(user.id, await getUserCacheVersion(user.id), {
    query,
    topK,
    useHybrid,
    rerank: useRerank,
    rewrite: useRewrite,
    filterDocumentId,
  });
  if (!fresh) {
    const hit = await cacheGet<CachedRetrieval>(cacheKey);
    if (hit) {
      addLogFields({ cache: "HIT", degraded: false, llmBudgetSpent: false });
      // Degraded results are never cached, so anything from the cache used real embeddings.
      return NextResponse.json(
        { ...hit, degraded: false, embeddingSource: "gemini", llmBudgetSpent: false },
        { headers: { "X-Cache": "HIT" } }
      );
    }
  }

  // Rewrite and rerank call the LLM, so together they cost one unit of the daily budget for search steps.
  // Once it is spent the search still runs, without them, and the response says so.
  const llmBudgetSpent = (useRerank || useRewrite) && (await guardLlmBudget(user.id, "search")) !== null;
  if (llmBudgetSpent) useRerank = useRewrite = false;
  addLogFields({ llmBudgetSpent });

  const trace = startTrace("retrieve", {
    input: { query, topK, useHybrid, rerank: useRerank, rewrite: useRewrite, filterDocumentId },
    tags: [
      useHybrid ? "hybrid" : "vector",
      ...(useRerank ? ["rerank"] : []),
      ...(useRewrite ? ["rewrite"] : []),
    ],
  });

  try {
    let searchQuery = query;
    if (useRewrite) {
      const rewriteSpan = trace?.span({ name: "rewrite-query", input: { query } });
      searchQuery = await rewriteQuery(query);
      rewriteSpan?.end({ output: { searchQuery, changed: searchQuery !== query } });
    }

    const embedSpan = trace?.span({ name: "embed-query", input: { query: searchQuery } });
    let queryEmbedding: number[] | undefined;
    let embeddingSource = "gemini/gemini-embedding-001";
    let embeddingCached = false;
    try {
      const r = await embedQueryCached(searchQuery);
      queryEmbedding = r.embedding;
      embeddingCached = r.cached;
    } catch (e) {
      [queryEmbedding] = mockEmbeddingsForTexts([searchQuery]);
      embeddingSource = "mock-fallback";
      logger.warn("embedding fallback: searching with a MOCK query vector, results are unreliable", {
        degraded: true,
        embeddingSource,
        err: e,
      });
    }
    const degraded = embeddingSource === "mock-fallback";
    const source = degraded ? "mock-fallback" : "gemini";
    addLogFields({ degraded, embeddingSource: source, hybrid: useHybrid });
    embedSpan?.end({ output: { embeddingSource, embeddingCached, dims: queryEmbedding?.length ?? 0 } });

    if (!queryEmbedding?.length) {
      trace?.update({ output: { error: "Failed to build query embedding" } });
      await flushTraces();
      return apiError(500, "internal_error", "Failed to build query embedding");
    }

    const fetchK = useRerank ? rerankCandidateCount(topK) : topK;
    const searchSpan = trace?.span({
      name: useHybrid ? "hybrid-search" : "vector-search",
      input: { topK, fetchK, filterDocumentId },
    });
    let raw;
    if (useHybrid) {
      raw = await hybridSearchDb(supabase, searchQuery, queryEmbedding, fetchK, filterDocumentId);
    } else {
      raw = await vectorSearch(supabase, queryEmbedding, fetchK, filterDocumentId);
    }
    searchSpan?.end({ output: { candidates: raw.length } });

    if (useRerank) {
      const rerankSpan = trace?.span({
        name: "llm-rerank",
        input: { candidates: raw.length, topK },
      });
      // Rerank against the original question — user intent, not the rewrite.
      raw = await rerankDocs(query, raw, topK);
      rerankSpan?.end({ output: raw.map((d) => ({ id: d.id, chunkIndex: d.metadata.chunkIndex })) });
    }

    const results = await vectorDocsToRetrievalResults(supabase, raw);
    trace?.update({
      output: {
        resultCount: results.length,
        results: results.map((r) => ({
          documentName: r.documentName,
          chunkIndex: r.chunkIndex,
          score: r.score,
          vectorScore: r.vectorScore,
          bm25Score: r.bm25Score,
        })),
      },
    });
    await flushTraces();
    const payload: CachedRetrieval = {
      results,
      ...(useRewrite && searchQuery !== query ? { rewrittenQuery: searchQuery } : {}),
    };
    // Never cache a response built from the mock-embedding fallback: it is near-random and
    // would stay wrong for the whole TTL after Gemini recovers. Nor one that skipped the rewrite or
    // rerank its cache key promises.
    if (embeddingSource !== "mock-fallback" && !llmBudgetSpent) {
      await cacheSet(cacheKey, payload, RETRIEVAL_TTL_SECONDS);
    }
    addLogFields({ cache: fresh ? "BYPASS" : "MISS", resultCount: results.length });
    return NextResponse.json(
      { ...payload, degraded, embeddingSource: source, llmBudgetSpent },
      { headers: { "X-Cache": fresh ? "BYPASS" : "MISS" } }
    );
  } catch (e) {
    void reportError("retrieval failed", e);
    trace?.update({ output: { error: e instanceof Error ? e.name : "unknown" } }); // the message can quote content
    await flushTraces();
    return apiError(500, "internal_error", "Retrieval failed");
  }
}

export const POST = withRoute("/api/retrieve", retrieve);
