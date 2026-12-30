import { useCallback, useEffect, useState } from "react";
import { deleteAllDocuments, deleteDocument, fetchDocuments } from "@/lib/client/documents";
import { errorToMessage } from "@/lib/client/http";
import type { StoredDocument } from "@/lib/client/types";

/** The user's document list as stored in Supabase, plus the actions that change it. */
export function useDocuments({ onError, onLoaded }: { onError: (msg: string) => void; onLoaded: () => void }) {
  const [documents, setDocuments] = useState<StoredDocument[]>([]);
  const [totalChunks, setTotalChunks] = useState(0);
  const [loading, setLoading] = useState(true);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [synced, setSynced] = useState(false); // documents exist in Supabase

  const load = useCallback(async (quiet = false) => {
    if (!quiet) setLoading(true);
    try {
      const data = await fetchDocuments();
      setLoadError(null);
      setDocuments(data.documents);
      setTotalChunks(data.totalChunks);
      if (data.documents.length) {
        setSynced(true);
        if (!quiet) onLoaded();
      }
    } catch (e) {
      console.error("[API /api/documents]", e);
      setDocuments([]);
      setTotalChunks(0);
      setLoadError(errorToMessage(e));
      setSynced(false);
    } finally {
      if (!quiet) setLoading(false);
    }
  }, [onLoaded]);

  useEffect(() => {
    void load();
  }, [load]);

  const patch = useCallback((id: string, changes: Partial<StoredDocument>) => {
    setDocuments((prev) => prev.map((d) => (d.id === id ? { ...d, ...changes } : d)));
  }, []);

  const add = (created: StoredDocument[]) => {
    setDocuments([...documents, ...created]);
    setLoadError(null);
    setTotalChunks((t) => t + created.reduce((s, d) => s + d.chunks, 0));
    setSynced(true);
  };

  const remove = async (id: string) => {
    const removed = documents.find((d) => d.id === id);
    try {
      await deleteDocument(id);
    } catch (e) {
      console.error("[API DELETE /api/documents/:id]", e);
      onError(errorToMessage(e));
      return;
    }
    const updated = documents.filter((d) => d.id !== id);
    setDocuments(updated);
    setTotalChunks((t) => Math.max(0, t - (removed?.chunks ?? 0)));
    if (!updated.length) setSynced(false);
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
    setDocuments([]);
    setTotalChunks(0);
    setLoadError(null);
    setSynced(false);
    return true;
  };

  return { documents, totalChunks, loading, loadError, synced, load, patch, add, remove, removeAll };
}

export type DocumentsState = ReturnType<typeof useDocuments>;
