import { useRef, useState } from "react";
import { fetchSummary } from "@/lib/client/chat";
import { errorToMessage } from "@/lib/client/http";
import type { DocSummary } from "@/lib/client/types";

/** On-demand LLM summaries, kept for the session. */
export function useDocSummaries({
  onError,
  onResolved,
}: {
  onError: (msg: string) => void;
  onResolved: (shown: string) => void;
}) {
  const [summaries, setSummaries] = useState<Record<string, DocSummary>>({});
  /** Documents being summarized now; each row shows only its own state. */
  const [loading, setLoading] = useState<ReadonlySet<string>>(new Set());
  const failures = useRef(new Map<string, string>());

  const summarize = async ({ id, name }: { id: string; name: string }) => {
    if (summaries[id] || loading.has(id)) return;
    setLoading((prev) => new Set(prev).add(id));
    try {
      const summary = await fetchSummary(id);
      setSummaries((prev) => ({ ...prev, [id]: summary }));
      const shown = failures.current.get(id);
      if (shown) onResolved(shown);
      failures.current.delete(id);
    } catch (err: unknown) {
      const message = `Could not summarize "${name}": ${errorToMessage(err)}`;
      failures.current.set(id, message);
      onError(message);
    } finally {
      setLoading((prev) => new Set([...prev].filter((other) => other !== id)));
    }
  };

  return { summaries, loading, summarize, reset: () => setSummaries({}) };
}

export type DocSummariesState = ReturnType<typeof useDocSummaries>;
