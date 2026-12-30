import { useRef, useState } from "react";
import { errorToMessage } from "@/lib/client/http";
import { fetchRetrieve } from "@/lib/client/retrieve";
import type { RetrievalResult } from "@/lib/retrievalResult";

/** State of the Chunk Inspector: search box, document filter, expanded rows and jump-to-chunk. */
export function useChunkInspector({
  useHybridSearch,
  onError,
}: {
  useHybridSearch: boolean;
  onError: (msg: string) => void;
}) {
  const [documentId, setDocumentId] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<RetrievalResult[] | null>(null);
  const [degraded, setDegraded] = useState(false); // the latest search used mock embeddings
  const [searching, setSearching] = useState(false);
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
  /** After navigating from chat Sources, scroll to this chunk. */
  const [jumpTarget, setJumpTarget] = useState<{ docId: string; chunkId: string } | null>(null);

  /** Only the newest search may write its results: a slow one for another document can finish later. */
  const latestSearch = useRef(0);

  const search = async () => {
    if (!query.trim()) return;
    const ticket = ++latestSearch.current;
    setSearching(true);
    try {
      const r = await fetchRetrieve({ query, topK: 20, useHybrid: useHybridSearch, filterDocumentId: documentId });
      if (ticket !== latestSearch.current) return;
      if (r.error) {
        console.error("[chunk search]", r.error);
        onError(r.error);
      }
      setResults(r.results);
      setDegraded(r.degraded);
    } catch (err: unknown) {
      console.error("[chunk search] unexpected", err);
      if (ticket !== latestSearch.current) return;
      onError(errorToMessage(err));
      setResults([]);
    } finally {
      if (ticket === latestSearch.current) setSearching(false);
    }
  };

  const toggle = (id: string, open: boolean) => setExpanded((prev) => ({ ...prev, [id]: open }));

  /** Open the inspector state on one retrieved chunk (the caller switches the view). */
  const jumpTo = (s: RetrievalResult) => {
    toggle(s.documentId, true);
    setDocumentId(s.documentId);
    setJumpTarget({ docId: s.documentId, chunkId: s.id });
  };

  /** A deleted document must not linger as the search filter. */
  const forgetDocument = (id: string) => setDocumentId((current) => (current === id ? null : current));

  const reset = () => {
    latestSearch.current++;
    setSearching(false);
    setDocumentId(null);
    setResults(null);
    setDegraded(false);
  };

  return {
    documentId, setDocumentId, query, setQuery, results, degraded, reset,
    searching, search, expanded, toggle, jumpTarget, jumpTo, clearJump: () => setJumpTarget(null),
    forgetDocument,
  };
}

export type ChunkInspectorState = ReturnType<typeof useChunkInspector>;
