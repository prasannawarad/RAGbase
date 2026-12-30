import { readJsonOnce } from "@/lib/client/http";
import type { StoredDocument } from "@/lib/client/types";
import type { VectorDoc } from "@/lib/vectorStore";

export type DocumentList = { documents: StoredDocument[]; totalChunks: number };

/** GET with the shared conventions: 401 goes to the login page, other failures throw the API's message. */
async function getJson<T>(url: string, what: string): Promise<T> {
  const res = await fetch(url);
  if (res.status === 401) {
    // Session expired mid-use: send the user to sign in again.
    window.location.href = "/login";
    throw new Error("Session expired");
  }
  const { parsed, parseError } = await readJsonOnce<T & { error?: string }>(res);
  if (!res.ok) throw new Error(parsed?.error || `Failed to load ${what} (${res.status})`);
  if (parseError || parsed === null) throw new Error(`Invalid response from ${what} API`);
  return parsed;
}

export async function fetchDocuments(): Promise<DocumentList> {
  const data = await getJson<Partial<DocumentList>>("/api/documents", "documents");
  return { documents: data.documents ?? [], totalChunks: data.totalChunks ?? 0 };
}

export async function fetchDocumentChunks(id: string): Promise<VectorDoc[]> {
  const data = await getJson<{ chunks?: VectorDoc[] }>(`/api/documents/${id}/chunks`, "chunks");
  return data.chunks ?? [];
}

async function sendDelete(url: string, failure: string): Promise<void> {
  const res = await fetch(url, { method: "DELETE" });
  const { parsed } = await readJsonOnce<{ error?: string }>(res);
  if (!res.ok) throw new Error(parsed?.error || `${failure} (${res.status})`);
}

export const deleteDocument = (id: string) => sendDelete(`/api/documents/${id}`, "Failed to delete document");
export const deleteAllDocuments = () => sendDelete("/api/documents", "Failed to clear database");
