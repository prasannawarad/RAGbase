import { useState } from "react";
import { fetchSummary } from "@/lib/client/chat";
import { errorToMessage } from "@/lib/client/http";
import type { DocSummary } from "@/lib/client/types";

/** On-demand LLM summaries, kept for the session. */
export function useDocSummaries(onError: (msg: string) => void) {
  const [summaries, setSummaries] = useState<Record<string, DocSummary>>({});
  const [loading, setLoading] = useState(false);

  const summarize = async (docId: string) => {
    if (summaries[docId]) return;
    setLoading(true);
    try {
      const summary = await fetchSummary(docId);
      setSummaries((prev) => ({ ...prev, [docId]: summary }));
    } catch (err: unknown) {
      onError(errorToMessage(err));
    } finally {
      setLoading(false);
    }
  };

  return { summaries, loading, summarize, reset: () => setSummaries({}) };
}

export type DocSummariesState = ReturnType<typeof useDocSummaries>;
