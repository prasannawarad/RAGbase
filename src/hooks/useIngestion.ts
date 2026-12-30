import { useEffect, useRef, useState } from "react";
import { chunkText } from "@/lib/chunker";
import { fetchUnfinishedDocuments } from "@/lib/client/documents";
import { errorToMessage } from "@/lib/client/http";
import { driveIngestion, queueDocument, type IngestProgress } from "@/lib/client/ingest";
import { extractPDFText } from "@/lib/client/pdf";
import type { ProcessLogEntry } from "@/lib/client/types";
import type { DocumentsState } from "@/hooks/useDocuments";
import type { RetrievalSettings } from "@/hooks/useRetrievalSettings";

const SUPPORTED_EXTENSIONS = ["txt", "md", "csv", "pdf"];

export const UPLOAD_BUSY = "Another upload is still running. Wait for it to finish, then add more.";

type SourceText = { name: string; text: string; pages?: number; fileType?: string };

const toPatch = (p: IngestProgress) => ({ status: p.status, chunksDone: p.chunksDone, error: p.error ?? null });

/** Uploads: extract → chunk → queue → embed, with progress; also resumes unfinished documents. */
export function useIngestion({
  docs,
  settings: { chunkSize, chunkOverlap },
  onError,
  onComplete,
}: {
  docs: DocumentsState;
  settings: RetrievalSettings;
  onError: (msg: string) => void;
  onComplete: () => void;
}) {
  const [processing, setProcessing] = useState(false);
  const [step, setStep] = useState("");
  const [progress, setProgress] = useState(0);
  const [log, setLog] = useState<ProcessLogEntry[]>([]);
  const { refresh, patch, syncCount, totalDocuments } = docs;
  /** Documents this tab is already driving, so an upload, a retry and a resume never double up. */
  const drivingRef = useRef<Set<string>>(new Set());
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
          drivingRef.current.add(id);
          void driveIngestion(id, (p) => patch(id, toPatch(p)))
            .then(() => refresh())
            .catch((err) => console.error("[resume ingestion]", id, err))
            .finally(() => drivingRef.current.delete(id));
        }
      })
      .catch((err) => console.error("[resume ingestion] could not list unfinished documents", err));
  }, [syncCount, refresh, patch]);

  const retry = (docId: string) => {
    if (drivingRef.current.has(docId)) return;
    drivingRef.current.add(docId);
    void driveIngestion(docId, (p) => patch(docId, toPatch(p)), { retry: true })
      .then(() => refresh())
      .catch((err) => onError(errorToMessage(err)))
      .finally(() => drivingRef.current.delete(docId));
  };

  const addLog = (msg: string) => setLog((prev) => [...prev, { time: new Date().toLocaleTimeString(), msg }]);

  /** `skipped` describes files left out of this upload; it stays visible whatever else goes wrong. */
  const processDocuments = async (texts: SourceText[], skipped = "") => {
    const finish = () => {
      setProcessing(false);
      updateBusy(false);
    };
    const report = (message: string) => onError([skipped, message].filter(Boolean).join(" "));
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

      for (const doc of chunked) {
        const { chunks } = doc;
        const avgChunkSize = chunks.length ? Math.round(chunks.reduce((s, c) => s + c.length, 0) / chunks.length) : 0;
        addLog(
          `Chunked "${doc.name}": ${chunks.length} chunks (avg ${avgChunkSize} chars)` +
            (doc.pages ? ` · ${doc.pages} pages` : "")
        );
        setStep(`Queueing "${doc.name}" (${chunks.length} chunks)...`);
        setProgress(percent(processedChunks));
        addLog(`POST /api/ingest — queueing ${chunks.length} chunks`);

        const { document, duplicate } = await queueDocument({
          documentName: doc.name,
          chunks,
          fileType: doc.fileType,
          pages: doc.pages,
        });
        if (duplicate) {
          addLog(`"${doc.name}" was already uploaded — reusing the existing copy (no embedding quota spent)`);
        }
        if (document.status !== "indexed") {
          addLog(`Embedding "${doc.name}" in batches (resumable)…`);
          const base = processedChunks;
          drivingRef.current.add(document.id);
          const result = await driveIngestion(document.id, (p) => {
            patch(document.id, toPatch(p));
            setStep(`Embedding "${doc.name}" — ${p.chunksDone}/${p.chunkCount} chunks`);
            setProgress(percent(base + p.chunksDone));
          }).finally(() => drivingRef.current.delete(document.id));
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
      addLog(`Saved to Supabase — ${created} document(s), ${processedChunks} chunks`);
      setProgress(100);
      setStep("Pipeline complete!");
      addLog(`Knowledge base ready: ${list.totalChunks} chunks in database`);

      setTimeout(() => {
        onComplete();
        finish();
        setStep("");
        setProgress(0);
      }, 1000);
    } catch (err: unknown) {
      console.error(err);
      const message = errorToMessage(err);
      addLog(`ERROR: ${message}`);
      report("Processing failed: " + message);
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
    const texts: SourceText[] = [];
    for (const file of files) {
      const ext = (file.name.split(".").pop() ?? "").toLowerCase();
      if (!SUPPORTED_EXTENSIONS.includes(ext)) {
        // The picker's `accept` is only a hint, and drops bypass it: never fail silently.
        unsupported.push(`"${file.name}"`);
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
          texts.push({ name: file.name, text: await file.text(), fileType: ext });
        } catch (err: unknown) {
          unreadable.push(`Could not read "${file.name}": ${errorToMessage(err)}`);
        }
      }
    }
    const skipped = [
      unsupported.length && `${unsupported.join(", ")} ${unsupported.length > 1 ? "aren't" : "isn't"} supported. Use PDF, TXT, MD or CSV.`,
      ...unreadable,
    ].filter(Boolean).join(" ");
    if (skipped) onError(skipped);
    if (texts.length) void processDocuments(texts, skipped);
    else updateBusy(false);
  };

  const submitText = (name: string, text: string) => {
    if (!begin()) return;
    void processDocuments([{ name: name || `Pasted Doc ${totalDocuments + 1}`, text, fileType: "text" }]);
  };

  return { busy, processing, step, progress, log, retry, uploadFiles, submitText };
}

export type IngestionState = ReturnType<typeof useIngestion>;
