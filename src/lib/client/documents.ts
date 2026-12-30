import type { DocumentPage } from "@/lib/api/documents";
import { readJsonOnce } from "@/lib/client/http";
import type { StoredDocument } from "@/lib/client/types";
import type { VectorDoc } from "@/lib/vectorStore";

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

export async function fetchDocumentPage(
  params: { cursor?: string; limit?: number; status?: "unfinished" } = {}
): Promise<DocumentPage> {
  const query = new URLSearchParams();
  for (const [key, value] of Object.entries(params)) if (value !== undefined) query.set(key, String(value));
  const qs = query.toString();
  const page = await getJson<DocumentPage>(`/api/documents${qs && `?${qs}`}`, "documents");
  if (!Array.isArray(page.documents)) throw new Error("Invalid response from documents API");
  return page;
}

/** Every document still waiting for embeddings, wherever it sits in the list. */
export async function fetchUnfinishedDocuments(): Promise<StoredDocument[]> {
  const found: StoredDocument[] = [];
  let cursor: string | undefined;
  do {
    const page = await fetchDocumentPage({ status: "unfinished", limit: 100, cursor });
    found.push(...page.documents);
    cursor = page.nextCursor ?? undefined;
  } while (cursor);
  return found;
}

export async function fetchDocumentText(id: string): Promise<string> {
  const data = await getJson<{ document: { text: string } }>(`/api/documents/${id}`, "document");
  return data.document.text;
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
