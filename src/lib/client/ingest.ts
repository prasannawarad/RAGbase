import { readJsonOnce, sleep } from "@/lib/client/http";

export type IngestProgress = {
  status: "queued" | "processing" | "indexed" | "failed";
  chunksDone: number;
  chunkCount: number;
  error?: string;
  retrying?: boolean;
};

/**
 * Drives server-side ingestion of one document to completion by calling the idempotent
 * /api/ingest/:id/process endpoint until the document is indexed or failed. Safe to call again
 * after a reload: the server keeps the staged chunks, so work resumes where it stopped.
 */
export async function driveIngestion(
  docId: string,
  onProgress: (p: IngestProgress) => void,
  opts: { retry?: boolean } = {}
): Promise<IngestProgress> {
  let query = opts.retry ? "?retry=1" : "";
  let lastDone = -1;
  let stalls = 0;
  for (;;) {
    const res = await fetch(`/api/ingest/${docId}/process${query}`, { method: "POST" });
    query = "";
    if (res.status === 429) {
      await sleep((Number(res.headers.get("Retry-After")) || 5) * 1000);
      continue;
    }
    if (res.status === 401) {
      window.location.href = "/login";
      throw new Error("Session expired");
    }
    const { parsed, parseError } = await readJsonOnce<IngestProgress & { code?: string }>(res);
    if (!res.ok || parseError || !parsed) {
      throw new Error((!parseError && parsed?.error) || `Ingestion step failed (${res.status})`);
    }
    onProgress(parsed);
    if (parsed.status === "indexed" || parsed.status === "failed") return parsed;

    if (parsed.chunksDone > lastDone) {
      stalls = 0;
      lastDone = parsed.chunksDone;
    } else {
      // No progress (embedding error being retried, or another tab holds the lease): back off.
      stalls++;
      if (stalls > 20) throw new Error("Ingestion is not making progress");
      await sleep(Math.min(2000 * stalls, 15000));
    }
  }
}

type IngestedDocument = { id: string; status: string };

/** POST /api/ingest: stores the chunk text and returns the (queued, or already existing) document. */
export async function queueDocument(payload: {
  documentName: string;
  chunks: string[];
  fileType?: string;
  pages?: number;
}): Promise<{ document: IngestedDocument; duplicate: boolean }> {
  const res = await fetch("/api/ingest", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const { parsed, parseError } = await readJsonOnce<{
    error?: string;
    details?: string;
    code?: string;
    document?: IngestedDocument;
    duplicate?: boolean;
  }>(res);
  if (!res.ok) {
    const base = parsed?.error || `Ingest failed (${res.status})`;
    const detail = typeof parsed?.details === "string" ? parsed.details.trim() : "";
    const code = typeof parsed?.code === "string" ? parsed.code.trim() : "";
    throw new Error([base, detail && `(${detail})`, code && `[${code}]`].filter(Boolean).join(" "));
  }
  if (parseError || !parsed) throw new Error("Invalid response from ingest API");
  if (!parsed.document) throw new Error("Ingest returned no document");
  return { document: parsed.document, duplicate: parsed.duplicate === true };
}
