import { useCallback, useEffect, useRef, useState } from "react";
import {
  appendPage,
  EMPTY_LIST,
  listFromPage,
  mergeFirstPage,
  patchInList,
  removeFromList,
  type DocumentList,
} from "@/lib/client/documentList";
import { deleteAllDocuments, deleteDocument, fetchDocumentPage } from "@/lib/client/documents";
import { errorToMessage } from "@/lib/client/http";
import type { StoredDocument } from "@/lib/client/types";

/**
 * The user's document list, loaded page by page, plus the actions that change it. `documents` is only what
 * has been loaded so far: use `totalDocuments` / `totalChunks` for counts, and pass `needAll` when a view
 * has to show every document.
 */
export function useDocuments({
  needAll,
  onError,
  onLoaded,
}: {
  needAll: boolean;
  onError: (msg: string) => void;
  onLoaded: () => void;
}) {
  const [list, setList] = useState(EMPTY_LIST);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [loadingMore, setLoadingMore] = useState(false);
  const [moreError, setMoreError] = useState<string | null>(null);
  /** Bumped every time the server's first page is applied, so ingestion can look for work to resume. */
  const [syncCount, setSyncCount] = useState(0);
  // The latest list, readable from async code without stale closures. Only change it through update().
  const listRef = useRef(list);
  const update = useCallback((change: (current: DocumentList) => DocumentList) => {
    listRef.current = change(listRef.current);
    setList(listRef.current);
  }, []);

  // First-page responses can arrive out of order, or describe the list as it was before a delete. Each request
  // takes a number; a response is dropped if a later request, or a delete, has already been applied.
  const seq = useRef(0);
  const applied = useRef(0);
  const fetchFirstPage = useCallback(async () => {
    const ticket = ++seq.current;
    const page = await fetchDocumentPage();
    if (ticket < applied.current) return null;
    applied.current = ticket;
    return page;
  }, []);
  const dropInFlight = () => {
    applied.current = ++seq.current;
  };

  /** (Re)load from scratch, with the loading state and error card. */
  const load = useCallback(async () => {
    setLoading(true);
    try {
      const page = await fetchFirstPage();
      if (!page) return;
      setLoadError(null);
      setMoreError(null);
      update(() => listFromPage(page));
      setSyncCount((n) => n + 1);
      if (page.documents.length) onLoaded();
    } catch (e) {
      console.error("[API /api/documents]", e);
      update(() => EMPTY_LIST);
      setLoadError(errorToMessage(e));
    } finally {
      setLoading(false);
    }
  }, [fetchFirstPage, onLoaded, update]);

  /** Quietly bring the first page and the totals up to date. Throws on failure, leaving the list as it was. */
  const refresh = useCallback(async (): Promise<DocumentList> => {
    const page = await fetchFirstPage();
    if (page) {
      setLoadError(null);
      update((l) => mergeFirstPage(l, page));
      setSyncCount((n) => n + 1);
    }
    return listRef.current;
  }, [fetchFirstPage, update]);

  const loadMore = useCallback(
    async (limit?: number) => {
      if (!listRef.current.nextCursor) return;
      setLoadingMore(true);
      setMoreError(null);
      try {
        // If the list changed meanwhile (a delete), the page no longer joins up with it: ask again from its new end.
        for (let cursor: string | null; (cursor = listRef.current.nextCursor); ) {
          const page = await fetchDocumentPage({ cursor, limit });
          if (listRef.current.nextCursor !== cursor) continue;
          const from = cursor;
          update((l) => appendPage(l, from, page));
          break;
        }
      } catch (e) {
        console.error("[API /api/documents] next page", e);
        setMoreError(errorToMessage(e));
      } finally {
        setLoadingMore(false);
      }
    },
    [update]
  );

  useEffect(() => {
    void load();
  }, [load]);

  // Views that list every document walk the remaining pages; an error stops the walk until Retry.
  useEffect(() => {
    if (needAll && list.nextCursor && !loadingMore && !moreError) void loadMore(100);
  }, [needAll, list.nextCursor, loadingMore, moreError, loadMore]);

  const patch = useCallback(
    (id: string, changes: Partial<StoredDocument>) => update((l) => patchInList(l, id, changes)),
    [update]
  );

  /** Resolves false (after reporting the error) when the server refused. */
  const remove = async (id: string): Promise<boolean> => {
    try {
      await deleteDocument(id);
    } catch (e) {
      console.error("[API DELETE /api/documents/:id]", e);
      onError(errorToMessage(e));
      return false;
    }
    dropInFlight();
    update((l) => removeFromList(l, id));
    // The server's totals are the truth (a half-embedded document has fewer chunks than planned).
    refresh().catch((e) => console.error("[API /api/documents] refresh after delete", e));
    return true;
  };

  /** Deletes everything; resolves false (after reporting the error) when the server refused. */
  const removeAll = async (): Promise<boolean> => {
    try {
      await deleteAllDocuments();
    } catch (e) {
      console.error("[API DELETE /api/documents]", e);
      onError(errorToMessage(e));
      return false;
    }
    dropInFlight();
    update(() => EMPTY_LIST);
    setLoadError(null);
    setMoreError(null);
    return true;
  };

  return {
    ...list,
    /** At least one document is stored in Supabase. */
    synced: list.totalDocuments > 0,
    hasMore: list.nextCursor !== null,
    loading, loadError, load, refresh, syncCount,
    loadingMore, moreError, loadMore,
    patch, remove, removeAll,
  };
}

export type DocumentsState = ReturnType<typeof useDocuments>;
