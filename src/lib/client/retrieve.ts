import { errorToMessage, readJsonOnce } from "@/lib/client/http";
import type { RetrievalResult } from "@/lib/retrievalResult";

type FetchRetrieveResult = {
  results: RetrievalResult[];
  error: string | null;
  /** The query was embedded with the mock fallback, so the ranking is close to random. */
  degraded: boolean;
  /** Rewrite or rerank was asked for but skipped: the user's daily LLM budget is spent. The results are plain ones. */
  llmBudgetSpent: boolean;
};

/** Failures are returned as `error`; only aborting `signal` rejects. */
export async function fetchRetrieve(params: {
  query: string;
  topK: number;
  useHybrid: boolean;
  rerank?: boolean;
  rewrite?: boolean;
  filterDocumentId?: string | null;
}, signal?: AbortSignal): Promise<FetchRetrieveResult> {
  try {
    const res = await fetch("/api/retrieve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query: params.query,
        topK: params.topK,
        useHybrid: params.useHybrid,
        rerank: params.rerank ?? false,
        rewrite: params.rewrite ?? false,
        filterDocumentId: params.filterDocumentId ?? null,
      }),
      signal,
    });
    const { parsed: data, parseError } = await readJsonOnce<{
      error?: string;
      results?: RetrievalResult[];
      degraded?: boolean;
      llmBudgetSpent?: boolean;
    }>(res);
    signal?.throwIfAborted(); // readJsonOnce reports a cancelled body as invalid JSON
    if (parseError || data === null) {
      const msg = res.ok ? "Invalid response from retrieve API" : `Retrieve failed (${res.status})`;
      console.error("[API /api/retrieve] invalid JSON", res.status, res.ok);
      return { results: [], error: msg, degraded: false, llmBudgetSpent: false };
    }
    if (!res.ok) {
      const msg = data.error || `Retrieve failed (${res.status})`;
      console.error("[API /api/retrieve]", res.status, msg);
      return { results: [], error: msg, degraded: false, llmBudgetSpent: false };
    }
    return {
      results: data.results ?? [],
      error: null,
      degraded: data.degraded === true,
      llmBudgetSpent: data.llmBudgetSpent === true,
    };
  } catch (e) {
    signal?.throwIfAborted();
    const msg = errorToMessage(e);
    console.error("[API /api/retrieve] network:", e);
    return { results: [], error: msg, degraded: false, llmBudgetSpent: false };
  }
}
