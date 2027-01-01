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

/** What a poll needs from a listed document. */
type ListedProgress = { id: string; status: string; chunksDone: number; chunks: number };
const POLL_MS = 2000;

/**
 * One /process call can embed for 20 seconds before it answers. Meanwhile this reads the count the server
 * keeps on each document. One timer and one request serve every tracked document.
 */
export function createProgressPoller(listUnfinished: () => Promise<ListedProgress[]>) {
  const tracked = new Map<string, { report: (p: IngestProgress) => void; last: number }>();
  let running = false;

  const run = async () => {
    running = true;
    for (;;) {
      await sleep(POLL_MS);
      if (!tracked.size) break;
      const rows = await listUnfinished().catch(() => []); // the /process call reports real errors
      for (const { id, status, chunksDone, chunks } of rows) {
        const entry = tracked.get(id);
        if (!entry || chunksDone <= entry.last) continue;
        entry.last = chunksDone;
        entry.report({ status: status as IngestProgress["status"], chunksDone, chunkCount: chunks });
      }
    }
    running = false;
  };

  return {
    /** Returns the function that stops tracking. */
    track(id: string, report: (p: IngestProgress) => void): () => void {
      tracked.set(id, { report, last: 0 });
      if (!running) void run();
      return () => void tracked.delete(id);
    },
  };
}

type IngestedDocument = { id: string; status: string };

/** The per-minute upload limit clears within a minute; the daily one can take hours. */
const LONGEST_WAIT_S = 60;
const MAX_WAITS = 5;

export class RateLimitedError extends Error {
  constructor(seconds: number) {
    const minutes = Math.ceil(seconds / 60);
    const time = minutes < 90 ? `${minutes} minute${minutes === 1 ? "" : "s"}` : `${Math.ceil(minutes / 60)} hours`;
    super(`Upload limit reached. Try again in about ${time}.`);
  }
}

/** The user pressed Stop (an aborted signal), as opposed to something going wrong. */
export const isStopped = (e: unknown) => e instanceof DOMException && e.name === "AbortError";

/**
 * POST /api/ingest: stores the chunk text and returns the (queued, or already existing) document. At the
 * per-minute limit it waits and tries again, calling `onWait` every second; `signal` ends the wait.
 */
export async function queueDocument(
  payload: { documentName: string; chunks: string[]; fileType?: string; pages?: number },
  { onWait, signal }: { onWait?: (secondsLeft: number) => void; signal?: AbortSignal } = {}
): Promise<{ document: IngestedDocument; duplicate: boolean }> {
  let res: Response;
  for (let waits = 0; ; waits++) {
    res = await fetch("/api/ingest", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (res.status !== 429) break;
    const seconds = Number(res.headers.get("Retry-After")) || 5;
    if (seconds > LONGEST_WAIT_S || waits === MAX_WAITS) throw new RateLimitedError(seconds);
    // Measured against the clock: browsers slow timers down in background tabs.
    const until = Date.now() + seconds * 1000;
    for (let left; (left = until - Date.now()) > 0; ) {
      onWait?.(Math.ceil(left / 1000));
      await sleep(Math.min(left, 1000), signal);
    }
  }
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
