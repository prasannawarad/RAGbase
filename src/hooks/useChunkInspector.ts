import { useEffect, useState } from "react";
import { fetchDocumentChunks } from "@/lib/client/documents";
import { errorToMessage } from "@/lib/client/http";
import { fetchRetrieve } from "@/lib/client/retrieve";
import type { StoredDocument } from "@/lib/client/types";
import type { RetrievalResult } from "@/lib/retrievalResult";
import type { VectorDoc } from "@/lib/vectorStore";

/** State of the Chunk Inspector: search box, document filter, expanded rows and jump-to-chunk. */
export function useChunkInspector({
  documents,
  visible,
  useHybridSearch,
  onError,
}: {
  documents: StoredDocument[];
  visible: boolean;
  useHybridSearch: boolean;
  onError: (msg: string) => void;
}) {
  const [documentId, setDocumentId] = useState<string | null>(null);
  const [query, setQuery] = useState("");
  const [results, setResults] = useState<RetrievalResult[] | null>(null);
  const [searching, setSearching] = useState(false);
  const [expanded, setExpanded] = useState<Record<string, boolean>>({});
  const [chunksByDocId, setChunksByDocId] = useState<Record<string, VectorDoc[]>>({});
  /** After navigating from chat Sources, scroll to this chunk. */
  const [jumpTarget, setJumpTarget] = useState<{ docId: string; chunkId: string } | null>(null);

  useEffect(() => {
    if (!visible || !documents.length) {
      setChunksByDocId({});
      return;
    }
    let cancelled = false;
    (async () => {
      const next: Record<string, VectorDoc[]> = {};
      await Promise.all(
        documents.map(async ({ id }) => {
          try {
            next[id] = await fetchDocumentChunks(id);
          } catch (e) {
            console.error(`[API /api/documents/${id}/chunks]`, e);
          }
        })
      );
      if (!cancelled) setChunksByDocId(next);
    })();
    return () => {
      cancelled = true;
    };
  }, [visible, documents]);

  useEffect(() => {
    if (!visible || !jumpTarget) return;
    if (!chunksByDocId[jumpTarget.docId]?.some((c) => c.id === jumpTarget.chunkId)) return;
    const t = window.setTimeout(() => {
      const el = document.querySelector(`[data-chunk-jump="${jumpTarget.chunkId}"]`);
      el?.scrollIntoView({ behavior: "smooth", block: "center" });
      setJumpTarget(null);
    }, 120);
    return () => clearTimeout(t);
  }, [visible, jumpTarget, chunksByDocId]);

  const search = async () => {
    if (!query.trim()) return;
    setSearching(true);
    try {
      const r = await fetchRetrieve({ query, topK: 20, useHybrid: useHybridSearch, filterDocumentId: documentId });
      if (r.error) {
        console.error("[chunk search]", r.error);
        onError(r.error);
      }
      setResults(r.results);
    } catch (err: unknown) {
      console.error("[chunk search] unexpected", err);
      onError(errorToMessage(err));
      setResults([]);
    } finally {
      setSearching(false);
    }
  };

  const toggle = (id: string, open: boolean) => setExpanded((prev) => ({ ...prev, [id]: open }));

  /** Open the inspector state on one retrieved chunk (the caller switches the view). */
  const jumpTo = (s: RetrievalResult) => {
    toggle(s.documentId, true);
    setDocumentId(s.documentId);
    setJumpTarget({ docId: s.documentId, chunkId: s.id });
  };

  return {
    documentId, setDocumentId, query, setQuery, results, clearResults: () => setResults(null),
    searching, search, expanded, toggle, chunksByDocId, jumpTo,
  };
}

export type ChunkInspectorState = ReturnType<typeof useChunkInspector>;
