import type { DocumentPage } from "@/lib/api/documents";
import type { StoredDocument } from "@/lib/client/types";

/** The part of the document list loaded so far, plus account-wide totals from the server. */
export type DocumentList = {
  documents: StoredDocument[];
  /** Where the next page starts; null once everything is loaded. */
  nextCursor: string | null;
  totalDocuments: number;
  totalChunks: number;
};

export const EMPTY_LIST: DocumentList = { documents: [], nextCursor: null, totalDocuments: 0, totalChunks: 0 };

export const listFromPage = (page: DocumentPage): DocumentList => ({
  documents: page.documents,
  nextCursor: page.nextCursor,
  totalDocuments: page.totalDocuments ?? page.documents.length,
  totalChunks: page.totalChunks ?? 0,
});

/**
 * Apply a fresh first page without throwing away later pages the user already loaded: everything up to the
 * page's last row is replaced (so new, changed and deleted documents show up) and the older tail is kept.
 */
export function mergeFirstPage(list: DocumentList, page: DocumentPage): DocumentList {
  const fresh = listFromPage(page);
  const last = page.documents.at(-1);
  const end = last ? list.documents.findIndex((d) => d.id === last.id) : -1;
  // Last page, or no older tail that joins up with it: the fresh page alone is the only consistent list.
  if (!page.nextCursor || end === -1 || end === list.documents.length - 1) return fresh;
  return { ...fresh, documents: [...page.documents, ...list.documents.slice(end + 1)], nextCursor: list.nextCursor };
}

/** Append the page requested with `cursor`; ignored if the list was reloaded or cleared in the meantime. */
export function appendPage(list: DocumentList, cursor: string, page: DocumentPage): DocumentList {
  if (list.nextCursor !== cursor) return list;
  const known = new Set(list.documents.map((d) => d.id));
  return {
    ...list,
    documents: [...list.documents, ...page.documents.filter((d) => !known.has(d.id))],
    nextCursor: page.nextCursor,
  };
}

export function removeFromList(list: DocumentList, id: string): DocumentList {
  const removed = list.documents.find((d) => d.id === id);
  if (!removed) return list;
  return {
    ...list,
    documents: list.documents.filter((d) => d.id !== id),
    totalDocuments: Math.max(0, list.totalDocuments - 1),
    totalChunks: Math.max(0, list.totalChunks - removed.chunks),
  };
}

export const patchInList = (list: DocumentList, id: string, changes: Partial<StoredDocument>): DocumentList => ({
  ...list,
  documents: list.documents.map((d) => (d.id === id ? { ...d, ...changes } : d)),
});
