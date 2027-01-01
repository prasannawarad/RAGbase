import { useCallback, useEffect, useRef, useState } from "react";
import { chunkText } from "@/lib/chunker";
import { fetchUnfinishedDocuments } from "@/lib/client/documents";
import { errorToMessage } from "@/lib/client/http";
import {
  createProgressPoller,
  driveIngestion,
  isStopped,
  queueDocument,
  RateLimitedError,
  type IngestProgress,
} from "@/lib/client/ingest";
import { extractPDFText } from "@/lib/client/pdf";
import { plural } from "@/lib/client/plural";
import type { ProcessLogEntry } from "@/lib/client/types";
import type { DocumentsState } from "@/hooks/useDocuments";
import type { RetrievalSettings } from "@/hooks/useRetrievalSettings";

const SUPPORTED_EXTENSIONS = ["txt", "md", "csv", "pdf"];

export const UPLOAD_BUSY = "Another upload is still running. Wait for it to finish, then add more.";

type SourceText = { name: string; text: string; pages?: number; fileType?: string };

const quote = (names: string[]) => names.map((n) => `"${n}"`).join(", ");
const joinText = (...parts: string[]) => parts.filter(Boolean).join(" ");

const toPatch = (p: IngestProgress) => ({ status: p.status, chunksDone: p.chunksDone, error: p.error ?? null });

/** Uploads: extract → chunk → queue → embed, with progress; also resumes unfinished documents. */
export function useIngestion({
  docs,
  settings: { chunkSize, chunkOverlap },
  onError,
  onResolved,
  onComplete,
}: {
  docs: DocumentsState;
  settings: RetrievalSettings;
  onError: (msg: string) => void;
  /** The problem reported as `shown` is solved: replace it with `rest`, unless something else is shown by now. */
  onResolved: (shown: string, rest: string) => void;
  onComplete: () => void;
}) {
  const [processing, setProcessing] = useState(false);
  const [step, setStep] = useState("");
  const [progress, setProgress] = useState(0);
  const [log, setLog] = useState<ProcessLogEntry[]>([]);
  const { refresh, patch, syncCount, totalDocuments } = docs;
  /** Documents this tab is already driving, so an upload, a retry and a resume never double up. */
  const drivingRef = useRef<Set<string>>(new Set());
  const [poller] = useState(() => createProgressPoller(fetchUnfinishedDocuments));
  /** Embed one document to the end, reporting progress from both the /process answers and the poller. */
  const drive = useCallback(
    async (id: string, onProgress: (p: IngestProgress) => void, opts?: { retry?: boolean }) => {
      let best = 0;
      const report = (p: IngestProgress) => {
        if (p.status === "processing" && p.chunksDone < best) return; // an older poll arriving late
        best = p.chunksDone;
        patch(id, toPatch(p));
        onProgress(p);
      };
      drivingRef.current.add(id);
      const untrack = poller.track(id, report);
      try {
        return await driveIngestion(id, report, opts);
      } finally {
        untrack();
        drivingRef.current.delete(id);
      }
    },
    [patch, poller]
  );
  /** The error shown for the last failed upload, and what is left of it once its document has been retried. */
  const failureRef = useRef<{ docId: string; shown: string; rest: string } | null>(null);
  /** Aborted when the user stops an upload: ends a wait at once, otherwise takes effect after the current file. */
  const stopRef = useRef<AbortController | null>(null);
  const [stopState, setStopState] = useState<"none" | "possible" | "stopping">("none");
  const stop = () => {
    stopRef.current?.abort();
    setStopState("stopping");
  };
  /** An upload is running. Its document is listed before its text is fully staged, so nothing is resumed meanwhile. */
  const uploadingRef = useRef(false);
  /** From picking files until the panel closes. Unlike uploadingRef it also covers PDF extraction and the final second. */
  const [busy, setBusy] = useState(false);
  const busyRef = useRef(false);
  const updateBusy = (value: boolean) => setBusy((busyRef.current = value));
  /** One upload at a time: a second one would replace the first one's progress and log. */
  const begin = () => {
    if (busyRef.current) {
      onError(UPLOAD_BUSY);
      return false;
    }
    updateBusy(true);
    onError("");
    return true;
  };

  // Resume documents left unfinished (tab closed or reloaded mid-upload). Asks the server each time the list
  // is synced instead of scanning the loaded rows: an unfinished document can be on a page nobody has opened.
  // Every upload ends with a refresh, so whatever is skipped while one runs is picked up right after it.
  useEffect(() => {
    if (!syncCount || uploadingRef.current) return;
    fetchUnfinishedDocuments()
      .then((unfinished) => {
        if (uploadingRef.current) return;
        for (const { id } of unfinished) {
          if (drivingRef.current.has(id)) continue;
          void drive(id, () => {})
            .then(() => refresh())
            .catch((err) => console.error("[resume ingestion]", id, err));
        }
      })
      .catch((err) => console.error("[resume ingestion] could not list unfinished documents", err));
  }, [syncCount, refresh, drive]);

  const retry = (docId: string) => {
    if (drivingRef.current.has(docId)) return;
    void drive(docId, () => {}, { retry: true })
      .then((result) => {
        const failure = failureRef.current;
        if (result.status === "indexed" && failure?.docId === docId) {
          failureRef.current = null;
          onResolved(failure.shown, failure.rest);
        }
        return refresh();
      })
      .catch((err) => onError(errorToMessage(err)));
  };

  const addLog = (msg: string) => setLog((prev) => [...prev, { time: new Date().toLocaleTimeString(), msg }]);

  /** `skipped` describes files left out of this upload; it stays visible whatever else goes wrong. */
  const processDocuments = async (texts: SourceText[], skipped = "") => {
    const finish = () => {
      setProcessing(false);
      setStopState("none");
      updateBusy(false);
    };
    const report = (message: string) => onError(joinText(skipped, message));
    const stopper = (stopRef.current = new AbortController());
    let current = 0; // index of the file being worked on
    let stored = false; // its text is on the server, so the Documents tab can finish it
    let currentId = "";
    failureRef.current = null;
    uploadingRef.current = true;
    setProcessing(true);
    setLog([]);

    try {
      addLog("Starting document processing pipeline...");
      setStep("Parsing documents...");
      setProgress(5);

      let created = 0;
      const chunked = texts.map((doc) => ({
        ...doc,
        chunks: chunkText(doc.text, { chunkSize, overlap: chunkOverlap }).map((c) => c.text),
      }));
      const totalChunks = Math.max(chunked.reduce((n, d) => n + d.chunks.length, 0), 1);
      const percent = (done: number) => 5 + Math.round((done / totalChunks) * 75);
      let processedChunks = 0;

      for (const [i, doc] of chunked.entries()) {
        const { chunks } = doc;
        [current, stored, currentId] = [i, false, ""];
        stopper.signal.throwIfAborted();
        // Stopping only makes sense while there is a file left that hasn't been sent.
        setStopState(i < chunked.length - 1 ? "possible" : "none");
        const avgChunkSize = chunks.length ? Math.round(chunks.reduce((s, c) => s + c.length, 0) / chunks.length) : 0;
        addLog(
          `Chunked "${doc.name}": ${plural(chunks.length, "chunk")} (avg ${avgChunkSize} chars)` +
            (doc.pages ? ` · ${plural(doc.pages, "page")}` : "")
        );
        const position = chunked.length > 1 ? `File ${i + 1} of ${chunked.length}: ` : "";
        const queueing = `${position}Queueing "${doc.name}" (${plural(chunks.length, "chunk")})...`;
        setStep(queueing);
        setProgress(percent(processedChunks));
        addLog(`POST /api/ingest — queueing ${plural(chunks.length, "chunk")}`);

        let waiting = false;
        const { document, duplicate } = await queueDocument(
          { documentName: doc.name, chunks, fileType: doc.fileType, pages: doc.pages },
          {
            signal: stopper.signal,
            onWait: (seconds) => {
              if (!waiting) addLog(`Upload limit per minute reached — waiting ${seconds} s before "${doc.name}"`);
              waiting = true;
              setStopState((s) => (s === "none" ? "possible" : s));
              setStep(`${position}Waiting ${seconds} s for the upload limit, then "${doc.name}"`);
            },
          }
        );
        [stored, currentId] = [true, document.id];
        if (waiting && i === chunked.length - 1) setStopState("none");
        if (duplicate) {
          addLog(`"${doc.name}" was already uploaded — reusing the existing copy (no embedding quota spent)`);
        }
        if (document.status !== "indexed") {
          addLog(`Embedding "${doc.name}" in batches (resumable)…`);
          const base = processedChunks;
          const embedding = (done: number, of: number) => {
            setStep(`${position}Embedding "${doc.name}" — ${done}/${of} chunks`);
            setProgress(percent(base + done));
          };
          embedding(0, chunks.length);
          const result = await drive(document.id, (p) => embedding(p.chunksDone, p.chunkCount));
          if (result.status === "failed") {
            throw new Error(`"${doc.name}" could not be indexed: ${result.error ?? "unknown error"}. You can retry it from the Documents tab.`);
          }
        }
        if (!duplicate) created++; // a duplicate upload returns the existing document
        processedChunks += chunks.length;
      }

      setProgress(92);
      setStep("Finalizing…");
      let list;
      uploadingRef.current = false;
      try {
        list = await refresh();
      } catch (err) {
        report(`Upload finished, but the document list could not be refreshed: ${errorToMessage(err)}. Reload the page to see it.`);
        finish();
        return;
      }
      addLog(`Saved to Supabase — ${plural(created, "document")}, ${plural(processedChunks, "chunk")}`);
      setProgress(100);
      setStep("Pipeline complete!");
      addLog(`Knowledge base ready: ${plural(list.totalChunks, "chunk")} in database`);

      setTimeout(() => {
        onComplete();
        finish();
        setStep("");
        setProgress(0);
      }, 1000);
    } catch (err: unknown) {
      const notUploaded = texts.slice(stored ? current + 1 : current).map((t) => t.name);
      const missing = notUploaded.length ? `Not uploaded: ${quote(notUploaded)}.` : "";
      if (isStopped(err)) {
        report(joinText("Upload stopped.", missing));
      } else if (err instanceof RateLimitedError) {
        report(joinText(err.message, missing));
      } else {
        console.error(err);
        const message = errorToMessage(err);
        addLog(`ERROR: ${message}`);
        const failed = `Processing failed: ${message}`.replace(/[^.!?]$/, "$&.");
        report(joinText(failed, missing));
        if (currentId) {
          failureRef.current = { docId: currentId, shown: joinText(skipped, failed, missing), rest: joinText(skipped, missing) };
        }
      }
      finish();
      uploadingRef.current = false;
      // Show what did get stored, including the failed document and its Retry button.
      refresh().catch((e) => console.error("[API /api/documents] refresh after failed upload", e));
    }
  };

  const uploadFiles = async (files: File[]) => {
    if (!files.length || !begin()) return;
    const unsupported: string[] = [];
    const unreadable: string[] = [];
    const empty: string[] = [];
    const texts: SourceText[] = [];
    for (const file of files) {
      const ext = (file.name.split(".").pop() ?? "").toLowerCase();
      if (!SUPPORTED_EXTENSIONS.includes(ext)) {
        // The picker's `accept` is only a hint, and drops bypass it: never fail silently.
        unsupported.push(file.name);
        continue;
      }
      if (ext === "pdf") {
        addLog(`Extracting text from PDF: ${file.name}...`);
        try {
          const { text, pages } = await extractPDFText(file);
          if (!text.trim()) throw new Error("No extractable text found in PDF");
          texts.push({ name: file.name, text, pages, fileType: "pdf" });
        } catch (err: unknown) {
          unreadable.push(`PDF extraction failed for "${file.name}": ${errorToMessage(err)}.`.replace(/\.\.$/, "."));
        }
      } else {
        try {
          const text = await file.text();
          if (text.trim()) texts.push({ name: file.name, text, fileType: ext });
          else empty.push(file.name);
        } catch (err: unknown) {
          unreadable.push(`Could not read "${file.name}": ${errorToMessage(err)}`);
        }
      }
    }
    const skipped = joinText(
      unsupported.length ? `${quote(unsupported)} ${unsupported.length > 1 ? "aren't" : "isn't"} supported. Use PDF, TXT, MD or CSV.` : "",
      empty.length ? `${quote(empty)} ${empty.length > 1 ? "contain" : "contains"} no text.` : "",
      ...unreadable
    );
    if (skipped) onError(skipped);
    if (texts.length) void processDocuments(texts, skipped);
    else updateBusy(false);
  };

  const submitText = (name: string, text: string) => {
    if (!begin()) return;
    void processDocuments([{ name: name || `Pasted Doc ${totalDocuments + 1}`, text, fileType: "text" }]);
  };

  return { busy, stopState, stop, processing, step, progress, log, retry, uploadFiles, submitText };
}

export type IngestionState = ReturnType<typeof useIngestion>;
