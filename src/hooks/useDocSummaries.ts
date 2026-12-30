import { useState } from "react";
import { fetchChatJson } from "@/lib/client/chat";
import { errorToMessage } from "@/lib/client/http";
import { buildSummaryPrompt } from "@/lib/client/prompts";
import type { DocSummary, StoredDocument } from "@/lib/client/types";

/** On-demand LLM summaries, kept for the session. */
export function useDocSummaries(onError: (msg: string) => void) {
  const [summaries, setSummaries] = useState<Record<string, DocSummary>>({});
  const [loading, setLoading] = useState(false);

  const summarize = async (doc: StoredDocument) => {
    if (summaries[doc.id]) return;
    setLoading(true);
    try {
      const res = await fetchChatJson(buildSummaryPrompt(doc.text));
      if (res.mode !== "summary") throw new Error("Unexpected summary response");
      const { mode: _mode, ...summary } = res;
      setSummaries((prev) => ({ ...prev, [doc.id]: summary }));
    } catch (err: unknown) {
      onError(errorToMessage(err));
    } finally {
      setLoading(false);
    }
  };

  return { summaries, loading, summarize, reset: () => setSummaries({}) };
}

export type DocSummariesState = ReturnType<typeof useDocSummaries>;
