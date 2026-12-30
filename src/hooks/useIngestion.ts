import { useEffect, useRef, useState } from "react";
import { chunkText } from "@/lib/chunker";
import { errorToMessage } from "@/lib/client/http";
import { driveIngestion, queueDocument, type IngestProgress } from "@/lib/client/ingest";
import { extractPDFText } from "@/lib/client/pdf";
import type { ProcessLogEntry, StoredDocument } from "@/lib/client/types";
import type { DocumentsState } from "@/hooks/useDocuments";
import type { RetrievalSettings } from "@/hooks/useRetrievalSettings";

const SUPPORTED_EXTENSIONS = ["txt", "md", "csv", "pdf"];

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
  const { documents, load, patch } = docs;

  // Resume ingestion for documents left unfinished (tab closed or reloaded mid-upload).
  const drivingRef = useRef<Set<string>>(new Set());
  useEffect(() => {
    for (const d of documents) {
      if ((d.status !== "queued" && d.status !== "processing") || drivingRef.current.has(d.id)) continue;
      drivingRef.current.add(d.id);
      void driveIngestion(d.id, (p) => patch(d.id, toPatch(p)))
        .then(() => load(true))
        .catch((err) => console.error("[resume ingestion]", d.id, err))
        .finally(() => drivingRef.current.delete(d.id));
    }
  }, [documents, load, patch]);

  const retry = (docId: string) => {
    if (drivingRef.current.has(docId)) return;
    drivingRef.current.add(docId);
    void driveIngestion(docId, (p) => patch(docId, toPatch(p)), { retry: true })
      .then(() => load(true))
      .catch((err) => onError(errorToMessage(err)))
      .finally(() => drivingRef.current.delete(docId));
  };

  const addLog = (msg: string) => setLog((prev) => [...prev, { time: new Date().toLocaleTimeString(), msg }]);

  const processDocuments = async (texts: SourceText[]) => {
    setProcessing(true);
    onError("");
    setLog([]);

    try {
      addLog("Starting document processing pipeline...");
      setStep("Parsing documents...");
      setProgress(5);

      const createdDocs: StoredDocument[] = [];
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

        const { document: queued, duplicate } = await queueDocument({
          documentName: doc.name,
          chunks,
          fileType: doc.fileType,
          pages: doc.pages,
        });
        let finalDoc = queued;
        if (duplicate) {
          addLog(`"${doc.name}" was already uploaded — reusing the existing copy (no embedding quota spent)`);
        }
        if (finalDoc.status !== "indexed") {
          addLog(`Embedding "${doc.name}" in batches (resumable)…`);
          const base = processedChunks;
          const result = await driveIngestion(finalDoc.id, (p) => {
            setStep(`Embedding "${doc.name}" — ${p.chunksDone}/${p.chunkCount} chunks`);
            setProgress(percent(base + p.chunksDone));
          });
          if (result.status === "failed") {
            throw new Error(`"${doc.name}" could not be indexed: ${result.error ?? "unknown error"}. You can retry it from the Documents tab.`);
          }
          finalDoc = { ...finalDoc, status: "indexed", chunksDone: result.chunksDone };
        }
        // A duplicate upload returns the existing document: don't list it twice.
        if (!documents.some((d) => d.id === finalDoc.id)) createdDocs.push(finalDoc);
        processedChunks += chunks.length;
      }

      setProgress(92);
      setStep("Finalizing…");
      docs.add(createdDocs);
      addLog(`Saved to Supabase — ${createdDocs.length} document(s), ${processedChunks} chunks`);
      setProgress(100);
      setStep("Pipeline complete!");
      addLog(`Knowledge base ready: ${[...documents, ...createdDocs].reduce((s, d) => s + d.chunks, 0)} chunks in database`);

      setTimeout(() => {
        onComplete();
        setProcessing(false);
        setStep("");
        setProgress(0);
      }, 1000);
    } catch (err: unknown) {
      console.error(err);
      const message = errorToMessage(err);
      addLog(`ERROR: ${message}`);
      onError("Processing failed: " + message);
      setProcessing(false);
    }
  };

  const uploadFiles = async (files: File[]) => {
    if (!files.length) return;
    const texts: SourceText[] = [];
    for (const file of files) {
      const ext = (file.name.split(".").pop() ?? "").toLowerCase();
      if (!SUPPORTED_EXTENSIONS.includes(ext)) {
        // The picker's `accept` is only a hint, and drops bypass it: never fail silently.
        onError(`"${file.name}" isn't supported. Use PDF, TXT, MD or CSV.`);
        continue;
      }
      if (ext === "pdf") {
        addLog(`Extracting text from PDF: ${file.name}...`);
        try {
          const { text, pages } = await extractPDFText(file);
          if (!text.trim()) throw new Error("No extractable text found in PDF");
          texts.push({ name: file.name, text, pages, fileType: "pdf" });
        } catch (err: unknown) {
          onError(`PDF extraction failed for "${file.name}": ${errorToMessage(err)}`);
        }
      } else {
        texts.push({ name: file.name, text: await file.text(), fileType: ext });
      }
    }
    if (texts.length) void processDocuments(texts);
  };

  const submitText = (name: string, text: string) =>
    void processDocuments([{ name: name || `Pasted Doc ${documents.length + 1}`, text, fileType: "text" }]);

  return { processing, step, progress, log, retry, uploadFiles, submitText };
}

export type IngestionState = ReturnType<typeof useIngestion>;
