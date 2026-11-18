"use client";

import ThemeToggle from "./ThemeToggle";
import Dialog from "./Dialog";
import { useState, useRef, useEffect, useMemo, useCallback } from "react";
import type { ChangeEvent, CSSProperties, DragEvent } from "react";

// ══════════════════════════════════════════════════════════════
// RAGBase — Document Intelligence & RAG Platform
// ─────────────────────────────────────────────────────────────
//   ✦ PDF support via pdf.js (dynamic CDN load)
//   ✦ Hybrid search: BM25 + Vector via Reciprocal Rank Fusion
//   ✦ Supabase + pgvector persistence
//   ✦ Streaming generation (answer text streams live)
// ══════════════════════════════════════════════════════════════

import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
  LineChart,
  Line,
  CartesianGrid,
} from "recharts";

import { chunkText } from "@/lib/chunker";
import type { RetrievalResult } from "@/lib/retrievalResult";
import type { VectorDoc } from "@/lib/vectorStore";
import { createEventDecoder, describeStep } from "@/lib/agent/events";

declare global {
  interface Window {
    pdfjsLib: {
      GlobalWorkerOptions: { workerSrc: string };
      getDocument: (opts: { data: ArrayBuffer }) => { promise: Promise<PDFDocumentProxy> };
    };
  }
}

interface PDFDocumentProxy {
  numPages: number;
  getPage: (n: number) => Promise<PDFPageProxy>;
}

interface PDFPageProxy {
  getTextContent: () => Promise<{ items: { str: string }[] }>;
}

type StoredDocument = {
  id: string;
  name: string;
  text: string;
  chunks: number;
  charCount: number;
  wordCount: number;
  avgChunkSize: number;
  pages?: number | null;
  fileType?: string;
  status?: string;
  chunksDone?: number;
  error?: string | null;
  uploadedAt?: string;
};

type ProcessLogEntry = { time: string; msg: string };

type ChatMessage =
  | {
      role: "user";
      text: string;
      timestamp: string;
    }
  | {
      id: string;
      role: "assistant";
      streaming: true;
      streamText: string;
      searchMode: "hybrid" | "vector";
      timestamp: string;
      /** Agent mode only: one line per finished graph step. */
      agentSteps?: string[];
    }
  | {
      id: string;
      role: "assistant";
      streaming: false;
      text: string;
      confidence: string;
      sourcesUsed: number[];
      keyEntities: string[];
      followUps: string[];
      retrievedChunks: RetrievalResult[];
      searchMode: "hybrid" | "vector";
      timestamp: string;
      streamText?: string;
      agentSteps?: string[];
    };

type QueryLogEntry = {
  question: string;
  timestamp: string;
  confidence: string;
  topScore: number;
  sourcesUsed: number;
  chunksSearched: number;
  searchMode: "hybrid" | "vector";
};

type DocSummary = {
  summary: string;
  topics?: string[];
  key_entities?: string[];
  sentiment?: string;
  complexity?: string;
};

function errorToMessage(err: unknown): string {
  if (err instanceof Error) return err.message || "Unknown error";
  if (typeof err === "string") return err;
  if (!err || typeof err !== "object") return "Unknown error";

  // Browser Event / ErrorEvent / PromiseRejectionEvent sometimes bubbles up here.
  const anyErr = err as Record<string, unknown>;
  const msg =
    (typeof anyErr.message === "string" && anyErr.message) ||
    (typeof anyErr.type === "string" && anyErr.type) ||
    (typeof anyErr.name === "string" && anyErr.name) ||
    "";
  if (msg) return msg;

  try {
    return JSON.stringify(err);
  } catch {
    return "Unknown error";
  }
}

// ─── PDF Extraction ───────────────────────────────────────────
// Dynamically loads pdf.js from CDN so we don't need a build step.
// Caches the loaded library in window.pdfjsLib after first load.
async function loadPDFJS(): Promise<Window["pdfjsLib"]> {
  if (window.pdfjsLib) return window.pdfjsLib;
  return new Promise((resolve, reject) => {
    const script = document.createElement("script");
    script.src = "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.min.js";
    script.onload = () => {
      window.pdfjsLib.GlobalWorkerOptions.workerSrc =
        "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js";
      resolve(window.pdfjsLib as Window["pdfjsLib"]);
    };
    script.onerror = () => reject(new Error("Failed to load PDF.js from CDN"));
    document.head.appendChild(script);
  });
}

async function extractPDFText(file: File) {
  const pdfjsLib = await loadPDFJS();
  const arrayBuffer = await file.arrayBuffer();
  const pdf = await pdfjsLib.getDocument({ data: arrayBuffer }).promise;
  const pageTexts: string[] = [];
  for (let i = 1; i <= pdf.numPages; i++) {
    const page = await pdf.getPage(i);
    const content = await page.getTextContent();
    // Join items; insert space between text runs, newline between pages
    pageTexts.push(
      content.items.map((item) => item.str).join(" ").replace(/\s{2,}/g, " ")
    );
  }
  return { text: pageTexts.join("\n\n"), pages: pdf.numPages };
}

// ─── Backend API (no API keys in the browser) ─────────────────
type ChatApiResponse =
  | { mode: "text"; text: string }
  | ({ mode: "summary" } & DocSummary);

/** Single read of JSON body; avoids crashes on HTML/plain error pages. */
async function readJsonOnce<T>(res: Response): Promise<{ parsed: T | null; parseError: boolean }> {
  try {
    const parsed = (await res.json()) as T;
    return { parsed, parseError: false };
  } catch {
    return { parsed: null, parseError: true };
  }
}

type IngestProgress = {
  status: "queued" | "processing" | "indexed" | "failed";
  chunksDone: number;
  chunkCount: number;
  error?: string;
  retrying?: boolean;
};

const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

/**
 * Drives server-side ingestion of one document to completion by calling the idempotent
 * /api/ingest/:id/process endpoint until the document is indexed or failed. Safe to call again
 * after a reload: the server keeps the staged chunks, so work resumes where it stopped.
 */
async function driveIngestion(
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

type FetchRetrieveResult = { results: RetrievalResult[]; error: string | null };

/** JSON responses only (e.g. document summary). RAG chat uses streaming text from /api/chat. */
async function fetchChatJson(prompt: string): Promise<ChatApiResponse> {
  let res: Response;
  try {
    res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt }),
    });
  } catch (e) {
    console.error("[API /api/chat] (JSON) network:", e);
    throw new Error(e instanceof Error ? e.message : "Network error");
  }
  const { parsed: data, parseError } = await readJsonOnce<{ error?: string } & ChatApiResponse>(res);
  if (parseError || data === null) {
    console.error("[API /api/chat] (JSON) invalid JSON", res.status);
    throw new Error(`Chat request failed (${res.status})`);
  }
  if (!res.ok) {
    const msg = data.error || `Chat API error (${res.status})`;
    console.error("[API /api/chat] (JSON)", res.status, msg);
    throw new Error(msg);
  }
  return data as ChatApiResponse;
}

/**
 * RAG chat: reads Gemini stream (text/plain) or JSON fallback ({ mode: "text", text }).
 * Calls onDelta with visible text (metadata block hidden while streaming).
 */
async function consumeRagChatResponse(
  prompt: string,
  onDelta: (displayText: string) => void
): Promise<string> {
  let res: Response;
  try {
    res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt }),
    });
  } catch (e) {
    console.error("[API /api/chat] (stream) network:", e);
    throw new Error(e instanceof Error ? e.message : "Network error");
  }

  const ct = res.headers.get("Content-Type") ?? "";
  const isTextStream =
    res.ok &&
    res.body &&
    (res.headers.get("X-Chat-Stream") === "1" || ct.includes("text/plain"));

  if (!res.ok) {
    const { parsed: errBody } = await readJsonOnce<{ error?: string }>(res);
    const msg = errBody?.error || `Chat request failed (${res.status})`;
    console.error("[API /api/chat]", res.status, msg);
    throw new Error(msg);
  }

  if (isTextStream) {
    const reader = res.body!.getReader();
    const decoder = new TextDecoder();
    let raw = "";
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        raw += decoder.decode(value, { stream: true });
        const displayText = raw.replace(/<metadata>[\s\S]*$/, "").trim();
        onDelta(displayText);
      }
    } catch (e) {
      console.error("[API /api/chat] stream read failed:", e);
      throw new Error(e instanceof Error ? e.message : "Chat stream interrupted");
    } finally {
      reader.releaseLock();
    }
    let out = raw.trim();
    if (!out.includes("<metadata>")) {
      out += `\n\n<metadata>{"confidence":"medium","sources_used":[],"key_entities":[],"follow_up_questions":[]}</metadata>`;
    }
    return out;
  }

  const { parsed: data, parseError } = await readJsonOnce<{ error?: string; mode?: string; text?: string }>(res);
  if (parseError || data === null) {
    console.error("[API /api/chat] invalid JSON (non-stream)", res.status);
    throw new Error(`Invalid chat response (${res.status})`);
  }
  if (data.mode === "text" && typeof data.text === "string") {
    const full = data.text;
    onDelta(full.replace(/<metadata>[\s\S]*$/, "").trim());
    return full;
  }
  console.error("[API /api/chat] unexpected shape", data);
  throw new Error("Unexpected chat response");
}

/**
 * Agent mode: POST /api/agent streams NDJSON events (src/lib/agent/events.ts). The server owns
 * retrieval, so the chunks the answer cites arrive as a `context` event.
 */
async function consumeAgentResponse(
  body: { question: string; topK: number; useHybrid: boolean; history: { role: "user" | "assistant"; text: string }[] },
  on: { step: (line: string) => void; context: (c: RetrievalResult[]) => void; delta: (displayText: string) => void }
): Promise<{ raw: string; context: RetrievalResult[] }> {
  let res: Response;
  try {
    res = await fetch("/api/agent", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
  } catch (e) {
    console.error("[API /api/agent] network:", e);
    throw new Error(e instanceof Error ? e.message : "Network error");
  }
  if (!res.ok || !res.body) {
    const { parsed: errBody } = await readJsonOnce<{ error?: string }>(res);
    const msg = errBody?.error || `Agent request failed (${res.status})`;
    console.error("[API /api/agent]", res.status, msg);
    throw new Error(msg);
  }

  let raw = "";
  let context: RetrievalResult[] = [];
  let failure: string | null = null;
  const decoder = createEventDecoder((e) => {
    if (e.type === "step") on.step(describeStep(e.step));
    else if (e.type === "context") {
      context = e.results;
      on.context(e.results);
    } else if (e.type === "delta") {
      raw += e.text;
      on.delta(raw.replace(/<metadata>[\s\S]*$/, "").trim());
    } else if (e.type === "error") failure = e.message;
  });
  const reader = res.body.getReader();
  const text = new TextDecoder();
  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) break;
      decoder.push(text.decode(value, { stream: true }));
    }
    decoder.push(text.decode());
    decoder.end();
  } catch (e) {
    console.error("[API /api/agent] stream read failed:", e);
    throw new Error(e instanceof Error ? e.message : "Agent stream interrupted");
  } finally {
    reader.releaseLock();
  }
  if (failure && !raw) throw new Error(failure);
  let out = raw.trim();
  if (!out.includes("<metadata>")) {
    out += `\n\n<metadata>{"confidence":"medium","sources_used":[],"key_entities":[],"follow_up_questions":[]}</metadata>`;
  }
  return { raw: out, context };
}

async function fetchRetrieve(params: {
  query: string;
  topK: number;
  useHybrid: boolean;
  rerank?: boolean;
  rewrite?: boolean;
  filterDocumentId?: string | null;
}): Promise<FetchRetrieveResult> {
  try {
    const res = await fetch("/api/retrieve", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        query: params.query,
        topK: params.topK,
        useHybrid: params.useHybrid,
        rerank: params.rerank ?? false,
        rewrite: params.rewrite ?? false,
        filterDocumentId: params.filterDocumentId ?? null,
      }),
    });
    const { parsed: data, parseError } = await readJsonOnce<{ error?: string; results?: RetrievalResult[] }>(res);
    if (parseError || data === null) {
      const msg = res.ok ? "Invalid response from retrieve API" : `Retrieve failed (${res.status})`;
      console.error("[API /api/retrieve] invalid JSON", res.status, res.ok);
      return { results: [], error: msg };
    }
    if (!res.ok) {
      const msg = data.error || `Retrieve failed (${res.status})`;
      console.error("[API /api/retrieve]", res.status, msg);
      return { results: [], error: msg };
    }
    return { results: data.results ?? [], error: null };
  } catch (e) {
    const msg = errorToMessage(e);
    console.error("[API /api/retrieve] network:", e);
    return { results: [], error: msg };
  }
}

// Parse streamed response into answer + metadata
type StreamMetadata = {
  confidence?: string;
  sources_used?: number[];
  key_entities?: string[];
  follow_up_questions?: string[];
};

function parseStreamedResponse(fullText: string) {
  const metaMatch = fullText.match(/<metadata>([\s\S]*?)<\/metadata>/);
  const answer = fullText.replace(/<metadata>[\s\S]*?<\/metadata>/, "").trim();
  let metadata: StreamMetadata = {};
  if (metaMatch) {
    try {
      metadata = JSON.parse(metaMatch[1].trim()) as StreamMetadata;
    } catch {
      /* ignore */
    }
  }
  return { answer, metadata };
}

// ─── Constants ───────────────────────────────────────────────
/** One place for the match-quality thresholds, so chips, borders and bars never disagree. */
function scoreTone(v: number): { chip: string; label: string; color: string } {
  if (v >= 0.6) return { chip: "chip-ok", label: "Strong", color: "var(--accent)" };
  if (v >= 0.4) return { chip: "chip-warn", label: "Fair", color: "var(--warn)" };
  return { chip: "chip-danger", label: "Weak", color: "var(--danger)" };
}

/** Keyboard activation (Enter/Space) for non-button elements that act like buttons, radios or checkboxes. */
function onActivate(action: () => void) {
  return (e: React.KeyboardEvent) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      action();
    }
  };
}

const SUPPORTED_EXTENSIONS = ["txt", "md", "csv", "pdf"];

const VIEWS = {
  UPLOAD: "upload", DOCUMENTS: "documents", CHAT: "chat",
  CHUNKS: "chunks", ANALYTICS: "analytics", PIPELINE: "pipeline",
};

const DEBUG_DISABLE_RECHARTS = false;
const DEBUG_DISABLE_PDF = false;

// ══════════════════════════════════════════════════════════════
export default function RAGBase() {
  // ─── Core State ─────────────────────────────────────────────
  const [view, setView] = useState<(typeof VIEWS)[keyof typeof VIEWS]>(VIEWS.UPLOAD);
  const [documents, setDocuments] = useState<StoredDocument[]>([]);
  const [totalChunks, setTotalChunks] = useState(0);
  const [chunksByDocId, setChunksByDocId] = useState<Record<string, VectorDoc[]>>({});

  // ─── Persistence State ──────────────────────────────────────
  const [dbLoading, setDbLoading] = useState(true); // loading from Supabase on mount
  const [docsLoading, setDocsLoading] = useState(true);
  const [dbSynced, setDbSynced] = useState(false); // documents exist in Supabase
  const [docsError, setDocsError] = useState<string | null>(null);

  // ─── Processing ─────────────────────────────────────────────
  const [processing, setProcessing] = useState(false);
  const [processStep, setProcessStep] = useState("");
  const [processProgress, setProcessProgress] = useState(0);
  const [processLog, setProcessLog] = useState<ProcessLogEntry[]>([]);

  // ─── Chat ───────────────────────────────────────────────────
  const [chatMessages, setChatMessages] = useState<ChatMessage[]>([]);
  const [chatInput, setChatInput] = useState("");
  const [chatLoading, setChatLoading] = useState(false);
  const [lastRetrieved, setLastRetrieved] = useState<RetrievalResult[]>([]);
  const [showRetrieval, setShowRetrieval] = useState(false);

  // ─── Chunk Inspector ────────────────────────────────────────
  const [selectedDocForChunks, setSelectedDocForChunks] = useState<string | null>(null);
  const [chunkSearchQuery, setChunkSearchQuery] = useState("");
  const [chunkSearchResults, setChunkSearchResults] = useState<RetrievalResult[] | null>(null);
  /** Expand rows in "All Chunks by Document" (controlled <details>). */
  const [chunksDocExpanded, setChunksDocExpanded] = useState<Record<string, boolean>>({});
  /** After navigating from chat Sources, scroll to this chunk in Chunk view. */
  const [chunkJumpTarget, setChunkJumpTarget] = useState<{ docId: string; chunkId: string } | null>(null);
  const [chunkSearchLoading, setChunkSearchLoading] = useState(false);

  // ─── Analytics / Summaries ──────────────────────────────────
  const [docSummaries, setDocSummaries] = useState<Record<string, DocSummary>>({});
  const [analyticsLoading, setAnalyticsLoading] = useState(false);
  const [queryLog, setQueryLog] = useState<QueryLogEntry[]>([]);

  // ─── Settings ───────────────────────────────────────────────
  const [chunkSize, setChunkSize] = useState(500);
  const [chunkOverlap, setChunkOverlap] = useState(100);
  const [topK, setTopK] = useState(5);
  const [similarityThreshold, setSimilarityThreshold] = useState(0.3);
  const [useHybridSearch, setUseHybridSearch] = useState(true);  // NEW: BM25 + Vector
  const [useRerank, setUseRerank] = useState(false);   // LLM listwise rerank (2nd stage)
  const [useRewrite, setUseRewrite] = useState(false); // LLM query rewrite before retrieval
  const [useAgent, setUseAgent] = useState(false);     // corrective-RAG agent (/api/agent)

  const [error, setError] = useState("");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [pasteOpen, setPasteOpen] = useState(false);
  const [confirmClearOpen, setConfirmClearOpen] = useState(false);
  const chatEndRef = useRef<HTMLDivElement | null>(null);
  const chatInputRef = useRef<HTMLInputElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const docFileInputRef = useRef<HTMLInputElement | null>(null);
  const sourcesBtnRef = useRef<HTMLButtonElement | null>(null);
  const sourcesCloseBtnRef = useRef<HTMLButtonElement | null>(null);
  const sourcesDialogRef = useRef<HTMLElement | null>(null);
  const lastFocusRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    console.log("[RAGBase] mounted");
    return () => console.log("[RAGBase] unmounted");
  }, []);

  useEffect(() => { chatEndRef.current?.scrollIntoView({ behavior: "smooth" }); }, [chatMessages]);

  useEffect(() => {
    if (!chatLoading && view === VIEWS.CHAT) chatInputRef.current?.focus();
  }, [chatLoading, view]);

  useEffect(() => {
    if (!sidebarOpen) return;
    const prev = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    return () => {
      document.body.style.overflow = prev;
    };
  }, [sidebarOpen]);

  // ─── Sources drawer: esc-to-close + focus trap + restore focus ─────────
  useEffect(() => {
    if (!showRetrieval) return;
    const openerEl = sourcesBtnRef.current;
    lastFocusRef.current = document.activeElement as HTMLElement | null;
    // Move focus into the dialog on open.
    queueMicrotask(() => sourcesCloseBtnRef.current?.focus());
    return () => {
      // Restore focus to opener (or previous focus) on close.
      queueMicrotask(() => (openerEl ?? lastFocusRef.current)?.focus());
    };
  }, [showRetrieval]);

  useEffect(() => {
    if (!showRetrieval) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        setShowRetrieval(false);
        return;
      }
      if (e.key !== "Tab") return;
      const root = sourcesDialogRef.current;
      if (!root) return;
      const focusables = Array.from(
        root.querySelectorAll<HTMLElement>(
          'button,[href],input,select,textarea,[tabindex]:not([tabindex="-1"])'
        )
      ).filter((el) => !el.hasAttribute("disabled") && el.tabIndex !== -1);
      if (focusables.length === 0) return;
      const first = focusables[0]!;
      const last = focusables[focusables.length - 1]!;
      const active = document.activeElement as HTMLElement | null;
      if (e.shiftKey) {
        if (!active || active === first || !root.contains(active)) {
          e.preventDefault();
          last.focus();
        }
      } else {
        if (!active || active === last || !root.contains(active)) {
          e.preventDefault();
          first.focus();
        }
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    return () => window.removeEventListener("keydown", onKeyDown, true);
  }, [showRetrieval]);

  // ─── Load documents from Supabase (mount + Retry) ────────────
  const refetchDocuments = useCallback(async (quiet = false) => {
    try {
      if (!quiet) {
        setDbLoading(true);
        setDocsLoading(true);
      }
      const res = await fetch("/api/documents");
      if (res.status === 401) {
        // Session expired mid-use — middleware will send us to the login page.
        window.location.href = "/login";
        return;
      }
      if (!res.ok) {
        const { parsed: errBody } = await readJsonOnce<{ error?: string }>(res);
        const msg = errBody?.error || `Failed to load documents (${res.status})`;
        console.error("[API /api/documents]", res.status, msg);
        setDocuments([]);
        setTotalChunks(0);
        setDocsError(msg);
        setDbSynced(false);
        return;
      }
      const { parsed: data, parseError } = await readJsonOnce<{
        error?: string;
        documents?: StoredDocument[];
        totalChunks?: number;
      }>(res);
      if (parseError || data === null) {
        console.error("[API /api/documents] invalid JSON", res.status);
        setDocuments([]);
        setTotalChunks(0);
        setDocsError("Invalid response from documents API");
        setDbSynced(false);
        return;
      }
      const docs = data.documents ?? [];
      setDocsError(null);
      setDocuments(docs);
      setTotalChunks(data.totalChunks ?? 0);
      if (docs.length) {
        setDbSynced(true);
        if (!quiet) setView(VIEWS.CHAT);
      }
    } catch (error: unknown) {
      console.error("Documents API failed:", error);
      setDocuments([]);
      setTotalChunks(0);
      setDocsError(error instanceof Error ? error.message : "Failed to load documents");
      setDbSynced(false);
    } finally {
      if (!quiet) {
        setDbLoading(false);
        setDocsLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    void refetchDocuments();
  }, [refetchDocuments]);

  // Resume ingestion for documents left unfinished (tab closed or reloaded mid-upload).
  const resumingRef = useRef<Set<string>>(new Set());
  useEffect(() => {
    for (const d of documents) {
      if ((d.status !== "queued" && d.status !== "processing") || resumingRef.current.has(d.id)) continue;
      resumingRef.current.add(d.id);
      void driveIngestion(d.id, (p) =>
        setDocuments((prev) =>
          prev.map((x) => (x.id === d.id ? { ...x, status: p.status, chunksDone: p.chunksDone, error: p.error ?? null } : x))
        )
      )
        .then(() => refetchDocuments(true))
        .catch((err) => console.error("[resume ingestion]", d.id, err))
        .finally(() => resumingRef.current.delete(d.id));
    }
  }, [documents, refetchDocuments]);

  const retryIngestion = (docId: string) => {
    if (resumingRef.current.has(docId)) return;
    resumingRef.current.add(docId);
    void driveIngestion(
      docId,
      (p) =>
        setDocuments((prev) =>
          prev.map((x) => (x.id === docId ? { ...x, status: p.status, chunksDone: p.chunksDone, error: p.error ?? null } : x))
        ),
      { retry: true }
    )
      .then(() => refetchDocuments(true))
      .catch((err) => setError(errorToMessage(err)))
      .finally(() => resumingRef.current.delete(docId));
  };

  useEffect(() => {
    if (view !== VIEWS.CHUNKS || !documents.length) {
      setChunksByDocId({});
      return;
    }
    let cancelled = false;
    (async () => {
      const next: Record<string, VectorDoc[]> = {};
      await Promise.all(
        documents.map(async (doc) => {
          try {
            const res = await fetch(`/api/documents/${doc.id}/chunks`);
            if (!res.ok) {
              console.error(`[API /api/documents/${doc.id}/chunks]`, res.status);
              return;
            }
            const { parsed: data, parseError } = await readJsonOnce<{ chunks?: VectorDoc[] }>(res);
            if (parseError || !data) {
              console.error(`[API /api/documents/${doc.id}/chunks] invalid JSON`);
              return;
            }
            if (data.chunks) next[doc.id] = data.chunks;
          } catch (e) {
            console.error(`[API /api/documents/${doc.id}/chunks]`, e);
          }
        })
      );
      if (!cancelled) setChunksByDocId(next);
    })();
    return () => {
      cancelled = true;
    };
  }, [view, documents]);

  useEffect(() => {
    if (view !== VIEWS.CHUNKS || !chunkJumpTarget) return;
    const chunks = chunksByDocId[chunkJumpTarget.docId];
    if (!chunks?.some((c) => c.id === chunkJumpTarget.chunkId)) return;
    const t = window.setTimeout(() => {
      const el = document.querySelector(`[data-chunk-jump="${chunkJumpTarget.chunkId}"]`);
      el?.scrollIntoView({ behavior: "smooth", block: "center" });
      setChunkJumpTarget(null);
    }, 120);
    return () => clearTimeout(t);
  }, [view, chunkJumpTarget, chunksByDocId]);

  const addLog = (msg: string) =>
    setProcessLog((prev) => [...prev, { time: new Date().toLocaleTimeString(), msg }]);

  // ─── Document Processing Pipeline ───────────────────────────
  const processDocuments = async (
    texts: { name: string; text: string; pages?: number; fileType?: string }[]
  ) => {
    setProcessing(true); setError(""); setProcessLog([]);

    try {
      addLog("Starting document processing pipeline...");
      setProcessStep("Parsing documents..."); setProcessProgress(5);

      const createdDocs: StoredDocument[] = [];
      const totalChunkEstimate = texts.reduce((acc, doc) => {
        const parts = chunkText(doc.text, { chunkSize, overlap: chunkOverlap });
        return acc + parts.length;
      }, 0);

      let processedChunks = 0;

      for (let di = 0; di < texts.length; di++) {
        const doc = texts[di];
        const chunks = chunkText(doc.text, { chunkSize, overlap: chunkOverlap });
        const avgChunkSize = chunks.length
          ? Math.round(chunks.reduce((s, c) => s + c.length, 0) / chunks.length)
          : 0;

        addLog(
          `Chunked "${doc.name}": ${chunks.length} chunks (avg ${avgChunkSize} chars)` +
            (doc.pages ? ` · ${doc.pages} pages` : "")
        );

        setProcessStep(`Queueing "${doc.name}" (${chunks.length} chunks)...`);
        const pct = 5 + Math.round((processedChunks / Math.max(totalChunkEstimate, 1)) * 75);
        setProcessProgress(pct);

        const chunkTexts = chunks.map((c) => c.text);
        addLog(`POST /api/ingest — queueing ${chunkTexts.length} chunks`);

        const ingestPayload: {
          documentName: string;
          chunks: string[];
          fileType?: string;
          pages?: number | null;
        } = {
          documentName: doc.name,
          chunks: chunkTexts,
        };
        if (doc.fileType) ingestPayload.fileType = doc.fileType;
        if (doc.pages != null) ingestPayload.pages = doc.pages;

        let res: Response;
        try {
          res = await fetch("/api/ingest", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(ingestPayload),
          });
        } catch (e) {
          console.error("[API /api/ingest] network:", e);
          throw new Error(e instanceof Error ? e.message : "Ingest network error");
        }
        const { parsed: payload, parseError } = await readJsonOnce<{
          error?: string;
          details?: string;
          code?: string;
          document?: StoredDocument;
        }>(res);
        if (!res.ok) {
          const base = (!parseError && payload?.error) || `Ingest failed (${res.status})`;
          const detail =
            !parseError && typeof payload?.details === "string" && payload.details.trim()
              ? payload.details.trim()
              : "";
          const code =
            !parseError && typeof payload?.code === "string" && payload.code.trim()
              ? payload.code.trim()
              : "";
          const msg = [base, detail && `(${detail})`, code && `[${code}]`].filter(Boolean).join(" ");
          console.error("[API /api/ingest]", res.status, msg);
          throw new Error(msg);
        }
        if (parseError || !payload) {
          console.error("[API /api/ingest] invalid JSON", res.status);
          throw new Error("Invalid response from ingest API");
        }
        if (!payload.document) throw new Error("Ingest returned no document");
        let finalDoc = payload.document;
        if ((payload as { duplicate?: boolean }).duplicate) {
          addLog(`"${doc.name}" was already uploaded — reusing the existing copy (no embedding quota spent)`);
        }
        if (finalDoc.status !== "indexed") {
          addLog(`Embedding "${doc.name}" in batches (resumable)…`);
          const base = processedChunks;
          const progress = await driveIngestion(finalDoc.id, (p) => {
            setProcessStep(`Embedding "${doc.name}" — ${p.chunksDone}/${p.chunkCount} chunks`);
            setProcessProgress(5 + Math.round(((base + p.chunksDone) / Math.max(totalChunkEstimate, 1)) * 75));
          });
          if (progress.status === "failed") {
            throw new Error(`"${doc.name}" could not be indexed: ${progress.error ?? "unknown error"}. You can retry it from the Documents tab.`);
          }
          finalDoc = { ...finalDoc, status: "indexed", chunksDone: progress.chunksDone };
        }
        // A duplicate upload returns the existing document: don't list it twice.
        if (!documents.some((d) => d.id === finalDoc.id)) createdDocs.push(finalDoc);
        processedChunks += chunks.length;
      }

      setProcessProgress(92);
      setProcessStep("Finalizing…");
      const updatedDocs = [...documents, ...createdDocs];
      setDocuments(updatedDocs);
      setDocsError(null);
      setTotalChunks((t) => t + createdDocs.reduce((s, d) => s + d.chunks, 0));
      setDbSynced(true);
      addLog(`Saved to Supabase — ${createdDocs.length} document(s), ${processedChunks} chunks`);

      setProcessProgress(100);
      setProcessStep("Pipeline complete!");
      addLog(`Knowledge base ready: ${updatedDocs.reduce((s, d) => s + d.chunks, 0)} chunks in database`);

      setTimeout(() => {
        setView(VIEWS.CHAT);
        setProcessing(false);
        setProcessStep("");
        setProcessProgress(0);
      }, 1000);
    } catch (err: unknown) {
      console.error(err);
      const message = errorToMessage(err);
      addLog(`ERROR: ${message}`);
      setError("Processing failed: " + message);
      setProcessing(false);
    }
  };

  // ─── File Handlers ───────────────────────────────────────────
  const handleFileUpload = async (e: ChangeEvent<HTMLInputElement>) => {
    const files = Array.from(e.target.files || []);
    // Reset so choosing the same file again still fires `change`. (The drop handler passes a plain object.)
    if (e.target instanceof HTMLInputElement) e.target.value = "";
    if (!files.length) return;
    const texts = [];

    for (const file of files) {
      const ext = (file.name.split(".").pop() ?? "").toLowerCase();
      if (!SUPPORTED_EXTENSIONS.includes(ext)) {
        // The picker's `accept` is only a hint; "All files" still lets anything through.
        setError(`"${file.name}" isn't supported. Use PDF, TXT, MD or CSV.`);
        continue;
      }
      if (ext === "pdf") {
        if (DEBUG_DISABLE_PDF) {
          setError(`PDF temporarily disabled (debug). Use .txt / .md / .csv for "${file.name}".`);
          continue;
        }
        addLog(`Extracting text from PDF: ${file.name}...`);
        try {
          const { text, pages } = await extractPDFText(file);
          if (!text.trim()) throw new Error("No extractable text found in PDF");
          texts.push({ name: file.name, text, pages, fileType: "pdf" });
        } catch (err: unknown) {
          const message = errorToMessage(err);
          setError(`PDF extraction failed for "${file.name}": ${message}`);
        }
      } else {
        texts.push({ name: file.name, text: await file.text(), fileType: ext });
      }
    }
    if (texts.length) processDocuments(texts);
  };

  const handlePasteText = () => setPasteOpen(true);

  const submitPastedText = (name: string, text: string) => {
    setPasteOpen(false);
    processDocuments([{ name: name || `Pasted Doc ${documents.length + 1}`, text, fileType: "text" }]);
  };

  const handleDrop = (e: DragEvent) => {
    e.preventDefault();
    const dropped = Array.from(e.dataTransfer.files);
    if (!dropped.length) return;
    // Unsupported files are reported by handleFileUpload, so a bad drop is never silent.
    const dt = new DataTransfer();
    dropped.forEach((f) => dt.items.add(f));
    handleFileUpload({ target: { files: dt.files } } as ChangeEvent<HTMLInputElement>);
  };

  const removeDocument = async (docId: string) => {
    const removed = documents.find((d) => d.id === docId);
    try {
      const res = await fetch(`/api/documents/${docId}`, { method: "DELETE" });
      const { parsed: data, parseError } = await readJsonOnce<{ error?: string }>(res);
      if (!res.ok) {
        const msg = (!parseError && data?.error) || `Failed to delete document (${res.status})`;
        console.error("[API DELETE /api/documents/:id]", res.status, msg);
        setError(msg);
        return;
      }
    } catch (e) {
      console.error("[API DELETE /api/documents/:id]", e);
      setError(e instanceof Error ? e.message : "Failed to delete document");
      return;
    }
    const updated = documents.filter((d) => d.id !== docId);
    setDocuments(updated);
    setChunksByDocId((prev) => {
      const next = { ...prev };
      delete next[docId];
      return next;
    });
    setTotalChunks((t) => Math.max(0, t - (removed?.chunks ?? 0)));
    if (!updated.length) setDbSynced(false);
  };

  const goToRetrievedSource = (s: RetrievalResult) => {
    setChunksDocExpanded((prev) => ({ ...prev, [s.documentId]: true }));
    setSelectedDocForChunks(s.documentId);
    setChunkJumpTarget({ docId: s.documentId, chunkId: s.id });
    setView(VIEWS.CHUNKS);
  };

  // ─── Chat / Q&A (Streaming) ───────────────────────────────
  const submitQuestion = async () => {
    if (!chatInput.trim() || chatLoading) return;
    const question = chatInput.trim();
    setChatInput(""); setChatLoading(true); setError("");
    setChatMessages((prev) => [
      ...prev,
      { role: "user", text: question, timestamp: new Date().toLocaleTimeString() },
    ]);

    try {
      const streamId = `stream_${Date.now()}`;
      const patchStream = (
        patch: (m: Extract<ChatMessage, { role: "assistant"; streaming: true }>) => ChatMessage
      ) =>
        setChatMessages((prev) =>
          prev.map((m) =>
            m.role === "assistant" && m.streaming && m.id === streamId ? patch(m) : m
          )
        );
      const history = chatMessages.slice(-6);
      let results: RetrievalResult[];
      let fullRaw: string;
      let agentSteps: string[] | undefined;

      if (useAgent) {
        // Agent mode: the server plans, retrieves, grades and (if needed) searches again,
        // then streams the answer. Retrieval settings other than topK / hybrid don't apply.
        agentSteps = [];
        setChatMessages((prev) => [
          ...prev,
          {
            id: streamId,
            role: "assistant",
            streaming: true,
            streamText: "",
            agentSteps: [],
            searchMode: useHybridSearch ? "hybrid" : "vector",
            timestamp: new Date().toLocaleTimeString(),
          },
        ]);
        const steps: string[] = agentSteps;
        const r = await consumeAgentResponse(
          {
            question,
            topK,
            useHybrid: useHybridSearch,
            history: history
              .map((m) => ({
                role: m.role,
                text: (m.role === "user" ? m.text : m.streaming ? m.streamText : m.text || "").slice(0, 4000),
              }))
              .filter((m) => m.text),
          },
          {
            step: (line) => {
              steps.push(line);
              patchStream((m) => ({ ...m, agentSteps: [...steps] }));
            },
            context: (c) => setLastRetrieved(c),
            delta: (displayText) => patchStream((m) => ({ ...m, streamText: displayText })),
          }
        );
        results = r.context;
        fullRaw = r.raw;
      } else {
        const { results: retrieved, error: retrieveErr } = await fetchRetrieve({
          query: question,
          topK,
          useHybrid: useHybridSearch,
          rerank: useRerank,
          rewrite: useRewrite,
        });
        if (retrieveErr) {
          console.warn("[chat] retrieval failed; continuing with empty context:", retrieveErr);
        }
        results = retrieved;
        if (useHybridSearch) {
          results = results.filter((r) => (r.vectorScore ?? 0) >= similarityThreshold);
        } else {
          results = results.filter((r) => (r.score ?? 0) >= similarityThreshold);
        }
        setLastRetrieved(results);

        const contextBlock = results
          .map(
            (c, i) =>
              `[Source ${i + 1}] (from: ${c.documentName}, chunk ${c.chunkIndex}; ` +
              (useHybridSearch
                ? `vector: ${((c.vectorScore ?? 0) * 100).toFixed(1)}%, bm25: ${c.bm25Score?.toFixed(2) || "N/A"}`
                : `relevance: ${((c.score ?? 0) * 100).toFixed(1)}%`) +
              `)\n${c.content}`
          )
          .join("\n\n");

        const historyBlock = history.length
          ? "\nRecent conversation:\n" +
            history
              .map((m) => {
                if (m.role === "user") return `${m.role}: ${m.text}`;
                if (m.streaming) return `${m.role}: ${m.streamText || ""}`;
                return `${m.role}: ${m.text || ""}`;
              })
              .join("\n") + "\n"
          : "";

        // Streaming-friendly prompt: answer first (streams live), metadata block at end (hidden during stream)
        const prompt = `You are RAGBase, a document intelligence assistant. Answer using ONLY the retrieved context.
${historyBlock}
Retrieved context:
---
${contextBlock}
---

Question: "${question}"

Rules:
1. Use ONLY information from the context above
2. Cite sources using [Source N] inline throughout your answer
3. If context is insufficient, say so clearly
4. Be specific and thorough
5. If sources conflict, mention the discrepancy

Write your full answer first (natural language, with [Source N] citations inline).
Then end your response with EXACTLY this block (replace values):

<metadata>{"confidence": "high|medium|low", "sources_used": [1, 2], "key_entities": ["entity1", "entity2"], "follow_up_questions": ["q1", "q2", "q3"]}</metadata>`;

        // Add a streaming placeholder message
        setChatMessages((prev) => [
          ...prev,
          {
            id: streamId,
            role: "assistant",
            streaming: true,
            streamText: "",
            searchMode: useHybridSearch ? "hybrid" : "vector",
            timestamp: new Date().toLocaleTimeString(),
          },
        ]);

        fullRaw = await consumeRagChatResponse(prompt, (displayText) =>
          patchStream((m) => ({ ...m, streamText: displayText }))
        );
      }

      const { answer, metadata } = parseStreamedResponse(fullRaw);

      const finalEntry: Extract<ChatMessage, { role: "assistant"; streaming: false }> = {
        id: streamId,
        role: "assistant",
        streaming: false,
        text: answer,
        confidence: metadata.confidence || "medium",
        sourcesUsed: metadata.sources_used || [],
        keyEntities: metadata.key_entities || [],
        followUps: metadata.follow_up_questions || [],
        retrievedChunks: results,
        searchMode: useHybridSearch ? "hybrid" : "vector",
        timestamp: new Date().toLocaleTimeString(),
        ...(agentSteps ? { agentSteps } : {}),
      };

      setChatMessages((prev) =>
        prev.map((m) =>
          m.role === "assistant" && "id" in m && m.id === streamId ? finalEntry : m
        )
      );
      setQueryLog((prev) => [
        ...prev,
        {
          question,
          timestamp: new Date().toLocaleString(),
          confidence: metadata.confidence || "medium",
          topScore: results[0]?.vectorScore || results[0]?.score || 0,
          sourcesUsed: metadata.sources_used?.length || 0,
          chunksSearched: results.length,
          searchMode: useHybridSearch ? "hybrid" : "vector",
        },
      ]);
    } catch (err: unknown) {
      console.error(err);
      setChatMessages((prev) =>
        prev.map((m) =>
          m.role === "assistant" && "streaming" in m && m.streaming
            ? ({
                id: m.id,
                role: "assistant",
                streaming: false,
                text: "Error processing your question. Please try again.",
                confidence: "low",
                sourcesUsed: [],
                keyEntities: [],
                followUps: [],
                retrievedChunks: [],
                searchMode: m.searchMode,
                timestamp: m.timestamp,
                agentSteps: m.agentSteps,
              } satisfies Extract<ChatMessage, { role: "assistant"; streaming: false }>)
            : m
        )
      );
      setError(errorToMessage(err));
    } finally {
      setChatLoading(false);
    }
  };

  // ─── Chunk Search (Hybrid) ────────────────────────────────
  const searchChunks = async () => {
    if (!chunkSearchQuery.trim()) return;
    setChunkSearchLoading(true);
    try {
      const { results, error: retrieveErr } = await fetchRetrieve({
        query: chunkSearchQuery,
        topK: 20,
        useHybrid: useHybridSearch,
        filterDocumentId: selectedDocForChunks,
      });
      if (retrieveErr) {
        console.error("[chunk search]", retrieveErr);
        setError(retrieveErr);
        setChunkSearchResults([]);
        return;
      }
      setChunkSearchResults(results);
    } catch (err: unknown) {
      console.error("[chunk search] unexpected", err);
      setError(errorToMessage(err));
      setChunkSearchResults([]);
    } finally {
      setChunkSearchLoading(false);
    }
  };

  // ─── Doc Summary ─────────────────────────────────────────
  const generateDocSummary = async (docId: string) => {
    const doc = documents.find((d) => d.id === docId);
    if (!doc || docSummaries[docId]) return;
    setAnalyticsLoading(true);
    try {
      const summaryRes = await fetchChatJson(
        `Summarize this document concisely. Respond ONLY in JSON:
{"summary": "2-3 sentence summary", "topics": ["topic1","topic2","topic3"], "key_entities": ["entity1","entity2"], "sentiment": "positive|neutral|negative", "complexity": "basic|intermediate|advanced"}

Document (first 3000 chars):
${doc.text.substring(0, 3000)}`
      );
      if (summaryRes.mode !== "summary") throw new Error("Unexpected summary response");
      const { mode: _m, ...parsed } = summaryRes;
      setDocSummaries((prev) => ({ ...prev, [docId]: parsed }));
    } catch (err: unknown) {
      setError(errorToMessage(err));
    } finally {
      setAnalyticsLoading(false);
    }
  };

  // ─── Analytics ───────────────────────────────────────────
  const storeStats = useMemo(() => {
    const byDoc: Record<string, { count: number; totalLen: number }> = {};
    documents.forEach((d) => {
      const name = d.name || "Unknown";
      byDoc[name] = {
        count: d.chunks,
        totalLen: d.text.length,
      };
    });
    return byDoc;
  }, [documents]);
  const chunkDistribution = useMemo(
    () =>
      Object.entries(storeStats).map(([name, data]) => ({
        name: name.length > 15 ? name.substring(0, 15) + "…" : name,
        chunks: data.count,
        avgSize: Math.round(data.totalLen / data.count),
      })),
    [storeStats]
  );
  const queryStats = useMemo(() => {
    if (!queryLog.length) return null;
    const avgScore = queryLog.reduce((s, q) => s + q.topScore, 0) / queryLog.length;
    const confCounts = { high: 0, medium: 0, low: 0 };
    queryLog.forEach((q) => {
      const k = q.confidence as keyof typeof confCounts;
      if (k in confCounts) confCounts[k]++;
    });
    return { avgScore, confCounts, total: queryLog.length };
  }, [queryLog]);

  // ─── Clear All ───────────────────────────────────────────
  const clearAll = async () => {
    setConfirmClearOpen(false);
    try {
      const res = await fetch("/api/documents", { method: "DELETE" });
      const { parsed: data, parseError } = await readJsonOnce<{ error?: string }>(res);
      if (!res.ok) {
        const msg = (!parseError && data?.error) || `Failed to clear database (${res.status})`;
        console.error("[API DELETE /api/documents]", res.status, msg);
        setError(msg);
        return;
      }
    } catch (e) {
      console.error("[API DELETE /api/documents]", e);
      setError(e instanceof Error ? e.message : "Failed to clear database");
      return;
    }
    setDocuments([]); setTotalChunks(0); setChunksByDocId({});
    setDocsError(null);
    setChatMessages([]); setLastRetrieved([]); setQueryLog([]);
    setDocSummaries({}); setChunkSearchResults(null);
    setView(VIEWS.UPLOAD);
    setDbSynced(false);
  };

  function renderTextWithCitations(
    text: string,
    onCitationClick: (sourceIndex: number) => void
  ) {
    const parts = text.split(/(\[Source\s+\d+\])/g);
    return parts.map((p, idx) => {
      const m = p.match(/^\[Source\s+(\d+)\]$/);
      if (!m) return <span key={idx}>{p}</span>;
      const n = Number(m[1]);
      if (!Number.isFinite(n) || n <= 0) return <span key={idx}>{p}</span>;
      return (
        <button
          key={idx}
          type="button"
          onClick={() => onCitationClick(n - 1)}
          className="hov mono"
          style={{
            display: "inline-flex",
            alignItems: "center",
            gap: 6,
            padding: "2px 8px",
            margin: "0 2px",
            borderRadius: 999,
            border: "1px solid var(--border)",
            background: "var(--primary-soft)",
            color: "var(--text-bright)",
            fontSize: 11,
            lineHeight: 1.4,
            cursor: "pointer",
            verticalAlign: "baseline",
          }}
        >
          {p}
        </button>
      );
    });
  }

  // ─── Sub-Components ──────────────────────────────────────
  const chunkScore = (c: { vectorScore?: number; score?: number }) => (useHybridSearch ? c.vectorScore : c.score) ?? 0;

  const ConfBadge = ({ level }: { level: string }) => {
    const tone = level === "high" ? "chip-ok" : level === "medium" ? "chip-warn" : "chip-danger";
    return (
      <span className={`chip ${tone}`} style={{ textTransform: "uppercase", letterSpacing: "0.05em", fontWeight: 800, fontFamily: "var(--font-mono), ui-monospace, monospace" }}>
        {level}
      </span>
    );
  };

  const SearchModeBadge = ({ mode }: { mode: "hybrid" | "vector" }) => (
    <span style={{
      fontSize: 11, fontWeight: 700, padding: "1px 6px", borderRadius: 4,
      background: mode === "hybrid" ? "color-mix(in srgb, var(--accent2) 9%, transparent)" : "color-mix(in srgb, var(--primary) 9%, transparent)",
      color: mode === "hybrid" ? "var(--accent2)" : "var(--primary)",
      fontFamily: "var(--font-mono), ui-monospace, monospace", textTransform: "uppercase", whiteSpace: "nowrap",
    }}>{mode === "hybrid" ? "⚡ Hybrid" : "◈ Vector"}</span>
  );

  /** Agent-mode step list: live (all steps shown) while streaming, collapsible afterwards. */
  const AgentTrace = ({ steps, live }: { steps: string[]; live: boolean }) => {
    const list = (
      <ol style={{ listStyle: "none", padding: 0, margin: 0, display: "grid", gap: 3 }}>
        {steps.map((s, i) => (
          <li key={i} className="mono" style={{ fontSize: 11, color: "var(--text)", lineHeight: 1.5, display: "flex", gap: 6, minWidth: 0 }}>
            <span style={{ color: "var(--accent)", flexShrink: 0 }}>✓</span>
            <span style={{ overflowWrap: "anywhere" }}>{s}</span>
          </li>
        ))}
      </ol>
    );
    if (live) return <div style={{ marginBottom: 8 }}>{list}</div>;
    return (
      <details style={{ marginBottom: 10 }}>
        <summary className="mono" style={{ fontSize: 11, color: "var(--muted)", cursor: "pointer", marginBottom: 4 }}>
          Agent trace ({steps.length} step{steps.length === 1 ? "" : "s"})
        </summary>
        {list}
      </details>
    );
  };

  const ScoreBar = ({ score, max = 1 }: { score: number; max?: number }) => (
    <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
      <div style={{ flex: 1, height: 4, background: "var(--surface3)", borderRadius: 2, overflow: "hidden" }}>
        <div style={{
          width: `${(score / max) * 100}%`, height: "100%", borderRadius: 2,
          background: scoreTone(score).color,
          transition: "width 0.6s ease",
        }} />
      </div>
      <span style={{
        fontSize: 12, fontWeight: 700, color: "var(--text-bright)",
        fontFamily: "var(--font-mono), ui-monospace, monospace", minWidth: 40,
      }}>{(score * 100).toFixed(1)}%</span>
    </div>
  );

  const fileTypeIcon = (type: string | undefined) => {
    if (type === "pdf") return "📕";
    if (type === "md") return "📝";
    if (type === "csv") return "📊";
    return "📄";
  };

  const documentsLoadErrorCard = docsError ? (
    <div
      style={{
        ...S.card,
        marginBottom: 16,
        border: "1px solid color-mix(in srgb, var(--danger) 35%, transparent)",
        background: "var(--danger-bg)",
      }}
    >
      <h3 style={{ fontSize: 15, fontWeight: 700, color: "var(--danger)", marginBottom: 10 }}>
        ⚠️ Failed to load documents
      </h3>
      <p style={{ fontSize: 13, color: "var(--text-bright)", lineHeight: 1.55, marginBottom: 14 }}>{docsError}</p>
      <button
        type="button"
        onClick={() => void refetchDocuments()}
        disabled={docsLoading}
        className="hov"
        style={{
          ...S.btnOut,
          borderColor: "var(--danger)",
          color: "var(--danger)",
          opacity: docsLoading ? 0.65 : 1,
          cursor: docsLoading ? "wait" : "pointer",
        }}
      >
        {docsLoading ? "Loading…" : "Retry"}
      </button>
    </div>
  ) : null;

  const renderSidebarContent = () => (
    <>
      <div style={S.sidebarTop}>
        <div style={S.logoRow}>
          <div style={S.logoGem}>R</div>
          <div>
            <div style={S.logoTitle}>RAGBase</div>
            <div style={S.logoSub}>Document Intelligence</div>
          </div>
        </div>
        <div style={{ marginTop: 8, display: "flex", alignItems: "center", gap: 5 }}>
          <div
            style={{
              width: 6,
              height: 6,
              borderRadius: "50%",
              background: dbLoading ? "var(--warn)" : dbSynced ? "var(--accent)" : "var(--border2)",
              flexShrink: 0,
            }}
          />
          <span style={{ fontSize: 11, color: "var(--text)", fontFamily: "var(--font-mono), ui-monospace, monospace" }}>
            {dbLoading ? "loading…" : dbSynced ? "Supabase synced" : "not persisted"}
          </span>
        </div>
        <div style={{ marginTop: 8, display: "flex", alignItems: "center", gap: 8 }}>
          <form action="/auth/signout" method="post">
            <button type="submit" className="hov" style={{ ...S.btnDanger, padding: "5px 10px", fontSize: 12 }}>
              Sign out
            </button>
          </form>
          <span className="hidden md:inline-flex">
            <ThemeToggle />
          </span>
        </div>
      </div>

      <div style={S.sidebarNav} className="flex-1 min-h-0 overflow-y-auto transition-all duration-200">
        {[
          { id: VIEWS.UPLOAD, icon: "⬆", label: "Upload" },
          { id: VIEWS.DOCUMENTS, icon: "📚", label: "Documents", count: documents.length },
          { id: VIEWS.CHAT, icon: "💬", label: "Chat", disabled: !documents.length },
          { id: VIEWS.CHUNKS, icon: "🔬", label: "Chunk Inspector", disabled: !documents.length },
          { id: VIEWS.ANALYTICS, icon: "📊", label: "Analytics", disabled: !documents.length },
          { id: VIEWS.PIPELINE, icon: "⚙️", label: "Pipeline" },
        ].map((item) => (
          <button
            key={item.id}
            className="hov"
            onClick={() => {
              if (item.disabled) return;
              setView(item.id);
              setSidebarOpen(false);
            }}
            style={{
              ...S.navItem,
              background: view === item.id ? "var(--surface3)" : "transparent",
              borderLeft: view === item.id ? "2px solid var(--primary)" : "2px solid transparent",
              opacity: item.disabled ? 0.35 : 1,
              cursor: item.disabled ? "not-allowed" : "pointer",
            }}
          >
            <span style={{ fontSize: 14 }}>{item.icon}</span>
            <span style={{ flex: 1, fontSize: 13 }}>{item.label}</span>
            {(item.count ?? 0) > 0 && <span style={S.badge}>{item.count}</span>}
          </button>
        ))}
      </div>

      <div className="mt-auto flex shrink-0 flex-col border-t border-[var(--border)] transition-all duration-200">
        <div className="grid grid-cols-3 gap-1 px-3.5 py-2.5 text-center text-xs md:text-sm">
          {[
            { label: "Docs", value: documents.length, color: "var(--primary)" },
            { label: "Chunks", value: totalChunks, color: "var(--accent)" },
            { label: "Queries", value: queryLog.length, color: "var(--accent2)" },
          ].map((s) => (
            <div key={s.label} style={S.statItem}>
              <span className="break-words" style={{ fontSize: 12, color: "var(--text)" }}>
                {s.label}
              </span>
              <span
                style={{
                  fontSize: 14,
                  fontWeight: 800,
                  color: s.color,
                  fontFamily: "var(--font-mono), ui-monospace, monospace",
                }}
              >
                {s.value}
              </span>
            </div>
          ))}
        </div>

        <div style={S.sidebarFoot}>
          <div style={{ marginBottom: 8, padding: "6px 10px", background: "var(--surface2)", borderRadius: 5 }}>
            <div
              style={{
                fontSize: 11,
                color: "var(--text)",
                marginBottom: 4,
                fontFamily: "var(--font-mono), ui-monospace, monospace",
                textTransform: "uppercase",
              }}
            >
              Search Mode
            </div>
            <div style={{ display: "flex", gap: 4 }}>
              {[
                { label: "Hybrid", value: true, color: "var(--accent2)" },
                { label: "Vector", value: false, color: "var(--primary)" },
              ].map((opt) => (
                <button
                  key={opt.label}
                  onClick={() => setUseHybridSearch(opt.value)}
                  style={{
                    flex: 1,
                    padding: "6px 0",
                    fontSize: 12,
                    fontWeight: 700,
                    border: "none",
                    borderRadius: 8,
                    cursor: "pointer",
                    fontFamily: "var(--font-mono), ui-monospace, monospace",
                    background: useHybridSearch === opt.value ? `color-mix(in srgb, ${opt.color} 14%, transparent)` : "transparent",
                    color: useHybridSearch === opt.value ? opt.color : "var(--text)",
                    boxShadow: useHybridSearch === opt.value ? `inset 0 0 0 1px color-mix(in srgb, ${opt.color} 35%, transparent)` : "none",
                  }}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
    </>
  );

  // ══════════════════════════════════════════════════════════
  // RENDER
  // ══════════════════════════════════════════════════════════
  return (
    <div
      className="ragbase app-shell flex min-h-0 overflow-hidden bg-transparent font-sans text-[var(--text)] transition-all duration-200"
    >
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-40 bg-[var(--overlay)] md:hidden"
          aria-hidden="true"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      <div
        className={`
          fixed inset-y-0 left-0 z-50 flex h-full w-64 shrink-0 flex-col overflow-hidden
          border-r border-[var(--border)] bg-[var(--surface)]
          transition-transform duration-300 ease-out
          ${sidebarOpen ? "translate-x-0" : "-translate-x-full"}
          md:static md:inset-auto md:z-auto md:translate-x-0
        `}
      >
        {renderSidebarContent()}
      </div>

      {/* ─── Main ─── */}
      <div className="flex h-full min-h-0 flex-1 flex-col">
        <div className="mobile-bar flex shrink-0 items-center justify-between border-b border-[var(--border)] bg-[var(--surface)] px-4 pb-3 md:hidden">
          <span className="font-display text-lg font-semibold tracking-tight text-[var(--text-bright)]">RAGBase</span>
          <div className="flex items-center gap-1">
            <ThemeToggle />
            <button
            type="button"
            className="inline-flex h-10 w-10 items-center justify-center text-lg text-[var(--text-bright)] transition-all duration-200"
            onClick={() => setSidebarOpen((prev) => !prev)}
            aria-label={sidebarOpen ? "Close menu" : "Open menu"}
          >
            ☰
          </button>
          </div>
        </div>
        <div className="border-b border-[var(--border)]" />
        <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
          <div className="flex min-h-0 flex-1 flex-col overflow-y-auto overflow-x-hidden">
            {/* Chat keeps the panel at viewport height (messages scroll inside it); every other view must let the
                panel grow with its content, or the opaque surface ends while content keeps going. */}
            <div
              className={`
                flex min-h-full flex-col rounded-none border border-[var(--border)] bg-[var(--surface)]
                [box-shadow:var(--shadow)]
                md:rounded-xl
                ${view === VIEWS.CHAT ? "" : "shrink-0"}
              `}
            >
              <div className="mx-auto flex w-full max-w-4xl flex-1 flex-col space-y-6 break-words px-4 pt-6 pb-6 sm:px-6 lg:px-8">
        {error && (
          <div className="break-words" style={S.errorBar}>
            <span>⚠️</span>
            <span style={{ flex: 1 }}>{error}</span>
            <button onClick={() => setError("")} style={{ background: "none", border: "none", color: "var(--danger)", cursor: "pointer" }}>✕</button>
          </div>
        )}

        {/* ─── Documents fetch loading ─── */}
        {docsLoading && (
          <div role="status" aria-label="Loading documents" style={{ ...S.card, marginBottom: 12 }}>
            <div className="skeleton" style={{ height: 14, width: "40%", marginBottom: 12 }} />
            <div className="skeleton" style={{ height: 10, width: "85%", marginBottom: 8 }} />
            <div className="skeleton" style={{ height: 10, width: "60%" }} />
          </div>
        )}

        {/* ═══════ PROCESSING ═══════ */}
        {processing && (
          <div style={{ padding: "40px 20px", animation: "fadeUp 0.4s ease" }}>
            <div style={{ maxWidth: 500, margin: "0 auto", textAlign: "center" }}>
              <div style={{ ...S.logoGem, width: 52, height: 52, fontSize: 24, margin: "0 auto 18px", animation: "glow 2s ease infinite" }}>R</div>
              <h3 style={{ fontSize: 16, fontWeight: 700, color: "var(--text-bright)", marginBottom: 6 }}>Processing Pipeline</h3>
              <p style={{ fontSize: 13, color: "var(--primary)", fontFamily: "var(--font-mono), ui-monospace, monospace", marginBottom: 16 }}>{processStep}</p>
              <div style={S.progressTrack}>
                <div style={{ ...S.progressFill, width: `${processProgress}%` }} />
              </div>
              <p style={{ fontSize: 11, color: "var(--text)", marginTop: 6 }}>{processProgress}%</p>
              <div style={{ marginTop: 20, background: "var(--surface)", border: "1px solid var(--border)", borderRadius: 8, padding: "12px 14px", textAlign: "left", maxHeight: 180, overflowY: "auto" }}>
                <div style={{ fontSize: 12, fontWeight: 700, color: "var(--primary)", marginBottom: 8, textTransform: "uppercase", fontFamily: "var(--font-mono), ui-monospace, monospace" }}>
                  Pipeline Log
                </div>
                {processLog.map((l, i) => (
                  <div key={i} style={{ fontSize: 11, color: l.msg.startsWith("ERROR") ? "var(--danger)" : "var(--text)", marginBottom: 3, fontFamily: "var(--font-mono), ui-monospace, monospace", lineHeight: 1.4 }}>
                    <span style={{ color: "var(--border2)", marginRight: 6 }}>{l.time}</span>{l.msg}
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* ═══════ UPLOAD ═══════ */}
        {view === VIEWS.UPLOAD && !processing && (
          <div className="reveal w-full" style={{ ["--d" as string]: "320ms" }}>
            <div className="reveal hero mt-4 mb-6 space-y-4 text-center" style={{ animation: "none", ["--d" as string]: "0ms" }}>
              <div className="kicker">Document intelligence workspace</div>
              <h1 className="font-display text-4xl font-medium leading-[1.08] tracking-tight text-[var(--text-bright)] sm:text-6xl">
                Ask your docs.
                <br />
                <em className="accent-italic">Prove every claim.</em>
              </h1>
              <p className="mx-auto max-w-2xl text-sm text-[var(--text)] sm:text-base">
                Upload a corpus, run hybrid retrieval, and get streaming answers with clickable citations.
              </p>
              <div className="flex flex-wrap items-center justify-center gap-2">
                <span className="chip chip-info">⚡ Hybrid search</span>
                <span className="chip chip-ok">✓ Cited answers</span>
                <span className="chip chip-warn">🔒 Private to your account</span>
              </div>
            </div>

            {documentsLoadErrorCard}

            {!docsError && !docsLoading && documents.length === 0 && (
              <div className="mx-auto mb-5 max-w-2xl rounded-xl border border-[var(--border)] bg-[var(--panel)] px-4 py-3 text-center">
                <span className="mono text-[11px] text-[var(--text)]">
                  No documents indexed yet. Drop files to start building your knowledge base.
                </span>
              </div>
            )}

            <input
              ref={fileInputRef}
              type="file"
              accept=".txt,.md,.csv,.pdf"
              multiple
              onChange={handleFileUpload}
              style={{ display: "none" }}
            />

            <div
              className="
                dropzone mx-auto w-full max-w-2xl cursor-pointer
                rounded-2xl p-8 text-center
                border border-dashed border-[var(--border)]
                bg-[var(--surface)]
                [box-shadow:var(--shadow-lg)]
                transition duration-200
                hover:border-[var(--border2)]
              "
              role="button"
              tabIndex={0}
              aria-label="Upload documents: drop files here or press Enter to browse"
              // Highlight via a data attribute (styled in globals.css) rather than React state, so dragging
              // over the zone doesn't re-render the whole component.
              onDragOver={(e) => {
                e.preventDefault();
                e.currentTarget.dataset.drag = "1";
              }}
              onDragLeave={(e) => {
                if (!e.currentTarget.contains(e.relatedTarget as Node | null)) delete e.currentTarget.dataset.drag;
              }}
              onDrop={(e) => {
                delete e.currentTarget.dataset.drag;
                handleDrop(e);
              }}
              onClick={() => fileInputRef.current?.click()}
              onKeyDown={onActivate(() => fileInputRef.current?.click())}
              style={{ marginBottom: 12 }}
            >
              <div className="mx-auto mb-4 flex h-12 w-12 items-center justify-center rounded-2xl border border-[var(--border)] bg-[var(--panel)] text-[var(--text-bright)] [box-shadow:var(--shadow-lg)]">
                <span className="mono text-sm">KB</span>
              </div>
              <h3 className="text-base font-semibold text-[var(--text-bright)] md:text-lg" style={{ marginBottom: 6 }}>
                Drop files to index
              </h3>
              <p className="text-sm text-[var(--text)] md:text-base">
                PDF, TXT, MD, CSV — multiple files supported.
              </p>
              <div style={{ marginTop: 12, display: "flex", justifyContent: "center", gap: 6 }}>
                {["PDF", "TXT", "MD", "CSV"].map((t) => (
                  <span
                    key={t}
                    className="mono"
                    style={{
                      fontSize: 12,
                      padding: "3px 10px",
                      borderRadius: 999,
                      background: "var(--panel)",
                      border: "1px solid var(--border)",
                      color: "var(--text)",
                    }}
                  >
                    {t}
                  </span>
                ))}
              </div>
            </div>

            <div style={{ textAlign: "center", margin: "14px 0" }}>
              <button onClick={handlePasteText} className="hov btn-ghost">
                Paste text
              </button>
            </div>

            {/* Architecture overview */}
            <div style={{ ...S.card, marginTop: 24 }}>
              <h3 style={S.cardTitle}>Architecture</h3>
              <div
                className="
                  grid
                  gap-5
                  grid-cols-1
                  sm:grid-cols-2
                  lg:grid-cols-3
                "
              >
                {[
                  { icon: "📕", title: "PDF + Text", desc: "pdf.js extraction, TXT/MD/CSV. Multi-file batch." },
                  { icon: "✂️", title: "Chunk", desc: `Sentence-aware splitting (~${chunkSize} chars, ${chunkOverlap} overlap)` },
                  { icon: "🧮", title: "Embed", desc: "768-dim vectors via POST /api/embed" },
                  { icon: "🗄️", title: "Index + Persist", desc: "Supabase pgvector + BM25 (server-side hybrid)" },
                  { icon: "⚡", title: "Hybrid Search", desc: "BM25 + Cosine via Reciprocal Rank Fusion" },
                  { icon: "🌊", title: "Stream Generate", desc: "Live streaming answers with [Source N] citations" },
                ].map((s, i) => (
                  <div
                    key={i}
                    className="
                      min-w-0 flex gap-2
                      p-4
                      rounded-xl
                      bg-[var(--panel)]
                      border border-[var(--border)]
                      hover:bg-[var(--panel-hover)]
                      transition
                    "
                  >
                    <span style={{ fontSize: 18 }}>{s.icon}</span>
                    <div className="min-w-0">
                      <div style={{ fontSize: 11, fontWeight: 700, color: "var(--text-bright)", marginBottom: 2 }}>{s.title}</div>
                      <div className="break-words" style={{ fontSize: 12, color: "var(--text)", lineHeight: 1.4 }}>{s.desc}</div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* ═══════ DOCUMENTS ═══════ */}
        {view === VIEWS.DOCUMENTS && (
          <div style={{ animation: "fadeUp 0.4s ease" }}>
            <div style={S.viewHead}>
              <div>
                <h2 className="font-display text-2xl font-semibold tracking-tight text-[var(--text-bright)] md:text-3xl" style={{ marginBottom: 3 }}>Knowledge Base</h2>
                <p className="text-sm text-[var(--text)] md:text-base">
                  {documents.length} documents · {totalChunks} vectors ·{" "}
                  <span style={{ color: dbSynced ? "var(--accent)" : "var(--text)" }}>
                    {dbSynced ? "✓ persisted" : "not saved"}
                  </span>
                </p>
              </div>
              <div style={{ display: "flex", gap: 8 }}>
                <button onClick={() => docFileInputRef.current?.click()} className="hov" style={S.btnPri}>+ Add</button>
                <input ref={docFileInputRef} type="file" accept=".txt,.md,.csv,.pdf" multiple onChange={handleFileUpload} style={{ display: "none" }} />
                {documents.length > 0 && (
                  <button onClick={() => setConfirmClearOpen(true)} className="hov" style={S.btnDanger}>Clear All + DB</button>
                )}
              </div>
            </div>

            {documents.length === 0 ? (
              docsError ? (
                documentsLoadErrorCard
              ) : (
                <div style={{ ...S.card, textAlign: "center", padding: "40px 20px" }}>
                  <div aria-hidden="true" style={{ fontSize: 32, marginBottom: 8 }}>📂</div>
                  <p style={{ fontSize: 15, fontWeight: 650, color: "var(--text-bright)", marginBottom: 4 }}>No documents yet</p>
                  <p style={{ fontSize: 13, color: "var(--text)", marginBottom: 16 }}>
                    Upload a PDF, TXT, MD or CSV, or paste text, to start asking questions.
                  </p>
                  <div style={{ display: "flex", gap: 8, justifyContent: "center", flexWrap: "wrap" }}>
                    <button type="button" onClick={() => docFileInputRef.current?.click()} className="hov" style={S.btnPri}>Upload files</button>
                    <button type="button" onClick={handlePasteText} className="hov btn-ghost">Paste text</button>
                  </div>
                </div>
              )
            ) : (
              <div style={{ display: "grid", gap: 10 }}>
                {documents.map((doc, i) => (
                  <div key={doc.id} style={{ ...S.card, animation: `slideIn 0.3s ease ${i * 0.04}s both` }}>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", flexWrap: "wrap", gap: 10 }}>
                      <div style={{ flex: "1 1 220px", minWidth: 0 }}>
                        <h3 style={{ fontSize: 15, fontWeight: 700, color: "var(--text-bright)", marginBottom: 6, overflowWrap: "anywhere" }}>
                          {fileTypeIcon(doc.fileType)} {doc.name}
                          {doc.pages && (
                            <span style={{ marginLeft: 8, fontSize: 12, color: "var(--accent2)", fontFamily: "var(--font-mono), ui-monospace, monospace" }}>
                              {doc.pages} pages
                            </span>
                          )}
                        </h3>
                        <div style={{ display: "flex", gap: "4px 12px", fontSize: 12, color: "var(--text)", flexWrap: "wrap", alignItems: "center" }}>
                          <span>{doc.charCount.toLocaleString()} chars</span>
                          <span>{doc.wordCount.toLocaleString()} words</span>
                          <span>{doc.chunks} chunks</span>
                          {doc.status && doc.status !== "indexed" && (
                            <>
                                  {doc.status === "failed" ? (
                                <span className="chip chip-danger">
                                  failed{doc.error ? ` — ${doc.error}` : ""}{" "}
                                  <button type="button" className="hov" style={{ textDecoration: "underline", fontWeight: 700 }} onClick={() => retryIngestion(doc.id)}>
                                    Retry
                                  </button>
                                </span>
                              ) : (
                                <span className="chip chip-warn">
                                  embedding {doc.chunksDone ?? 0}/{doc.chunks}…
                                </span>
                              )}
                            </>
                          )}
                          <span>avg {doc.avgChunkSize} chars/chunk</span>
                          <span style={{ color: "var(--text)" }}>{doc.uploadedAt}</span>
                        </div>
                      </div>
                      <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
                        {!docSummaries[doc.id] && (
                          <button
                            onClick={() => generateDocSummary(doc.id)}
                            className="hov"
                            disabled={analyticsLoading}
                            style={{ ...S.btnOut, padding: "4px 10px", fontSize: 11 }}
                          >
                            {analyticsLoading ? "..." : "✨ Summarize"}
                          </button>
                        )}
                        <button onClick={() => removeDocument(doc.id)} className="hov" style={{ ...S.btnDanger, padding: "4px 10px", fontSize: 11 }}>
                          Remove
                        </button>
                      </div>
                    </div>

                    {docSummaries[doc.id] && (
                      <div style={{ marginTop: 10, padding: "12px 14px", background: "var(--surface2)", borderRadius: 6, borderLeft: "2px solid var(--primary)" }}>
                        <p style={{ fontSize: 12, color: "var(--text-bright)", lineHeight: 1.5, marginBottom: 8 }}>
                          {docSummaries[doc.id].summary}
                        </p>
                        <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                          {docSummaries[doc.id].topics?.map((t, ti) => (
                            <span key={ti} style={{ fontSize: 12, padding: "2px 8px", borderRadius: 4, background: "color-mix(in srgb, var(--primary) 9%, transparent)", color: "var(--primary)", fontFamily: "var(--font-mono), ui-monospace, monospace" }}>{t}</span>
                          ))}
                          <span style={{ fontSize: 12, padding: "2px 8px", borderRadius: 4, background: "color-mix(in srgb, var(--accent2) 9%, transparent)", color: "var(--accent2)", fontFamily: "var(--font-mono), ui-monospace, monospace" }}>
                            {docSummaries[doc.id].complexity}
                          </span>
                          <span style={{ fontSize: 12, padding: "2px 8px", borderRadius: 4, background: "color-mix(in srgb, var(--accent) 9%, transparent)", color: "var(--accent)", fontFamily: "var(--font-mono), ui-monospace, monospace" }}>
                            {docSummaries[doc.id].sentiment}
                          </span>
                        </div>
                      </div>
                    )}

                    <div style={{ marginTop: 8, padding: "8px 10px", background: "var(--surface2)", borderRadius: 4, fontSize: 11, color: "var(--text)", fontFamily: "var(--font-mono), ui-monospace, monospace", maxHeight: 60, overflow: "hidden", lineHeight: 1.5 }}>
                      {doc.text.substring(0, 250)}…
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* ═══════ CHAT ═══════ */}
        {view === VIEWS.CHAT && (
          <div
            className="flex min-h-0 flex-1 flex-col"
            style={{ animation: "fadeUp 0.4s ease" }}
          >
            <div className="mb-3.5 flex flex-col gap-3 border-b border-[var(--border)] pb-3 sm:flex-row sm:items-start sm:justify-between">
              <div className="min-w-0">
                <h2 className="font-display text-2xl font-semibold tracking-tight text-[var(--text-bright)] md:text-3xl" style={{ marginBottom: 3 }}>
                  Knowledge Q&A
                </h2>
                <div className="flex flex-wrap items-center gap-2" style={{ marginTop: 2 }}>
                  <p className="text-sm text-[var(--text)] md:text-base">{documents.length} docs · {totalChunks} chunks</p>
                  <SearchModeBadge mode={useHybridSearch ? "hybrid" : "vector"} />
                  <span style={{ fontSize: 12, color: "var(--accent)", fontFamily: "var(--font-mono), ui-monospace, monospace" }}>⟳ Streaming</span>
                </div>
              </div>
              <div className="flex shrink-0 flex-wrap gap-2">
                <button
                  ref={sourcesBtnRef}
                  onClick={() => setShowRetrieval((v) => !v)}
                  className="hov"
                  style={{ ...S.btnOut, padding: "5px 12px", fontSize: 11, borderColor: showRetrieval ? "var(--primary)" : "var(--border)" }}
                >
                  Sources
                </button>
                <button onClick={() => setChatMessages([])} className="hov" style={{ ...S.btnOut, padding: "5px 12px", fontSize: 11 }}>Clear</button>
              </div>
            </div>

            <div className="flex min-h-0 flex-1 flex-col gap-4 lg:flex-row lg:gap-3.5">
              {/* Chat Column */}
              <div className="flex min-h-0 min-w-0 flex-1 flex-col">
                <div className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto pb-2.5">
                  {chatMessages.length === 0 && (
                    <div className="panel mx-auto w-full max-w-[720px] p-4 sm:p-5">
                      <div className="flex flex-col gap-4">
                        <div className="min-w-0">
                          <div className="kicker">Start a session</div>
                          <div className="mt-1 text-sm font-semibold text-[var(--text-bright)]">
                            Ask a question about your indexed documents
                          </div>
                          <div className="mt-1 text-xs text-[var(--muted)]">
                            Tip: click any <span className="mono">[Source N]</span> pill to open the sources drawer.
                          </div>
                        </div>
                        <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                          {[
                            "Summarize the main themes across the documents.",
                            "What are the key risks mentioned? Cite sources.",
                            "List important numbers and where they appear.",
                          ].map((q) => (
                            <button
                              key={q}
                              type="button"
                              className="hov mono"
                              onClick={() => {
                                setChatInput(q);
                                chatInputRef.current?.focus();
                              }}
                              style={{
                                padding: "10px 12px",
                                borderRadius: 12,
                                border: "1px solid var(--border)",
                                background: "var(--surface)",
                                color: "var(--text-bright)",
                                fontSize: 12,
                                lineHeight: 1.45,
                                textAlign: "left",
                              }}
                            >
                              {q}
                            </button>
                          ))}
                        </div>
                      </div>
                    </div>
                  )}

                  {chatMessages.map((msg, mi) => (
                    <div key={mi} style={{
                      display: "flex",
                      justifyContent: msg.role === "user" ? "flex-end" : "flex-start",
                      animation: "fadeUp 0.3s ease",
                    }}>
                      {msg.role === "user" ? (
                        <div
                          style={{
                            maxWidth: "min(88%, 560px)",
                            padding: "11px 14px",
                            borderRadius: "16px 16px 4px 16px",
                            background:
                              "var(--btn-bg)",
                            color: "var(--btn-fg)",
                            boxShadow: "var(--shadow)",
                          }}
                        >
                          <p style={{ fontSize: 13, lineHeight: 1.55, fontWeight: 550 }}>{msg.text}</p>
                          <p className="mono" style={{ fontSize: 11, opacity: 0.7, marginTop: 6, textAlign: "right" }}>
                            {msg.timestamp}
                          </p>
                        </div>
                      ) : msg.streaming ? (
                        /* ─── Streaming message ─── */
                        <div style={{ maxWidth: "min(94%, 680px)", padding: "12px 16px", borderRadius: "16px 16px 16px 4px", background: "var(--panel)", border: "1px solid var(--border)" }}>
                          {msg.agentSteps && <AgentTrace steps={msg.agentSteps} live />}
                          <div className="mono" style={{ fontSize: 12, color: "var(--primary-text)", marginBottom: 8, display: "flex", alignItems: "center", gap: 8 }}>
                            <span style={{ animation: "pulse 1s infinite" }}>⟳</span>{" "}
                            {msg.agentSteps && !msg.streamText ? "Agent working…" : "Generating…"}
                          </div>
                          <p style={{ fontSize: 13, color: "var(--text-bright)", lineHeight: 1.6, whiteSpace: "pre-wrap" }}>
                            {msg.streamText || " "}
                            <span className="streaming-cursor" />
                          </p>
                        </div>
                      ) : (
                        /* ─── Final assistant message ─── */
                        <div style={{ maxWidth: "min(94%, 680px)", padding: "14px 16px", borderRadius: "16px 16px 16px 4px", background: "var(--panel)", border: "1px solid var(--border)" }}>
                          <div style={{ display: "flex", gap: 6, alignItems: "center", marginBottom: 8, flexWrap: "wrap" }}>
                            <ConfBadge level={msg.confidence} />
                            <SearchModeBadge mode={msg.searchMode} />
                            {msg.agentSteps && <span className="chip chip-info mono" style={{ fontSize: 11 }}>Agent</span>}
                            <span className="mono" style={{ fontSize: 12, color: "var(--muted)" }}>{msg.timestamp}</span>
                          </div>
                          {msg.agentSteps && msg.agentSteps.length > 0 && <AgentTrace steps={msg.agentSteps} live={false} />}
                          <p style={{ fontSize: 13, color: "var(--text-bright)", lineHeight: 1.8, marginBottom: 10, whiteSpace: "pre-wrap" }}>
                            {renderTextWithCitations(msg.text, (sourceIdx) => {
                              const src = msg.retrievedChunks[sourceIdx];
                              if (!src) return;
                              setLastRetrieved(msg.retrievedChunks);
                              setShowRetrieval(true);
                            })}
                          </p>
                          {msg.retrievedChunks.length > 0 && (
                            <div style={{ marginBottom: 10, display: "flex", gap: 8, flexWrap: "wrap" }}>
                              <button
                                type="button"
                                onClick={() => {
                                  setLastRetrieved(msg.retrievedChunks);
                                  setShowRetrieval(true);
                                }}
                                className="hov mono"
                                style={{
                                  padding: "6px 10px",
                                  borderRadius: 999,
                                  border: "1px solid var(--border)",
                                  background: "var(--panel)",
                                  color: "var(--text-bright)",
                                  fontSize: 11,
                                }}
                              >
                                Open sources ({msg.retrievedChunks.length})
                              </button>
                            </div>
                          )}
                          {msg.keyEntities?.length > 0 && (
                            <div style={{ display: "flex", gap: 4, flexWrap: "wrap", marginBottom: 8 }}>
                              {msg.keyEntities.map((e, ei) => (
                                <span key={ei} style={{ fontSize: 12, padding: "2px 7px", borderRadius: 4, background: "color-mix(in srgb, var(--accent) 8%, transparent)", color: "var(--accent)", fontFamily: "var(--font-mono), ui-monospace, monospace" }}>{e}</span>
                              ))}
                            </div>
                          )}
                          {msg.followUps?.length > 0 && (
                            <div style={{ marginTop: 8, paddingTop: 8, borderTop: "1px solid var(--border)" }}>
                              <p style={{ fontSize: 12, color: "var(--text)", marginBottom: 4, fontFamily: "var(--font-mono), ui-monospace, monospace", textTransform: "uppercase" }}>Follow-ups</p>
                              {msg.followUps.map((q, qi) => (
                                <button
                                  key={qi}
                                  onClick={() => { setChatInput(q); chatInputRef.current?.focus(); }}
                                  className="hov"
                                  style={{ display: "block", width: "100%", textAlign: "left", padding: "4px 8px", marginBottom: 3, background: "transparent", border: "1px solid var(--border)", borderRadius: 4, color: "var(--primary)", fontSize: 11, cursor: "pointer", fontFamily: "'Plus Jakarta Sans', sans-serif" }}
                                >
                                  → {q}
                                </button>
                              ))}
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  ))}

                  {chatLoading &&
                    !chatMessages.some(
                      (m) => m.role === "assistant" && "streaming" in m && m.streaming
                    ) && (
                    <div style={{ display: "flex", justifyContent: "flex-start" }}>
                      <div style={{ padding: "12px 16px", borderRadius: 10, background: "var(--surface2)", border: "1px solid var(--border)" }}>
                        <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
                          {[0, 1, 2].map((i) => (
                            <div key={i} style={{ width: 5, height: 5, borderRadius: "50%", background: "var(--primary)", animation: `pulse 1s ease ${i * 0.15}s infinite` }} />
                          ))}
                          <span style={{ fontSize: 11, color: "var(--text)", fontFamily: "var(--font-mono), ui-monospace, monospace", marginLeft: 6 }}>
                            Embedding → {useHybridSearch ? "BM25+Vector" : "Vector"} search → Streaming…
                          </span>
                        </div>
                      </div>
                    </div>
                  )}
                  <div ref={chatEndRef} />
                </div>

                <div style={{ display: "flex", gap: 8, padding: "12px 0", borderTop: "1px solid var(--border)" }}>
                  <input
                    ref={chatInputRef}
                    type="text"
                    placeholder="Ask about your documents…"
                    value={chatInput}
                    onChange={(e) => setChatInput(e.target.value)}
                    onKeyDown={(e) => e.key === "Enter" && submitQuestion()}
                    disabled={chatLoading}
                    style={{ ...S.input, flex: 1, padding: "11px 14px", fontSize: 13 }}
                  />
                  <button
                    onClick={submitQuestion}
                    disabled={chatLoading || !chatInput.trim()}
                    className="hov"
                    style={{ ...S.btnPri, opacity: chatLoading || !chatInput.trim() ? 0.4 : 1 }}
                  >
                    Send →
                  </button>
                </div>
              </div>

              {/* Sources Drawer */}
              {showRetrieval && (
                <>
                  <div
                    className="fixed inset-0 z-[60] bg-[var(--overlay)]"
                    aria-hidden="true"
                    onClick={() => setShowRetrieval(false)}
                  />
                  <aside
                    className="
                      fixed right-0 top-0 z-[70] h-full w-[min(420px,92vw)]
                      border-l border-[var(--border)] bg-[var(--surface)]
                      [box-shadow:var(--shadow-lg)]
                    "
                    role="dialog"
                    aria-modal="true"
                    aria-label="Sources"
                    ref={sourcesDialogRef as unknown as React.RefObject<HTMLElement>}
                  >
                    <div className="flex h-full flex-col">
                      <div className="flex items-start justify-between gap-3 border-b border-[var(--border)] px-4 py-3">
                        <div className="min-w-0">
                          <div className="mono text-[11px] uppercase tracking-[0.18em] text-[var(--text)]">
                            Sources · {lastRetrieved.length}
                          </div>
                          <div className="mt-1 text-sm font-semibold text-[var(--text-bright)]">
                            Retrieved chunks
                          </div>
                          <div className="mt-1 text-xs text-[var(--muted)]">
                            {useHybridSearch ? "Hybrid fusion (BM25 + vector → RRF)" : "Vector similarity"}
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() => setShowRetrieval(false)}
                          ref={sourcesCloseBtnRef}
                          className="hov mono"
                          style={{
                            padding: "8px 10px",
                            borderRadius: 12,
                            border: "1px solid var(--border)",
                            background: "var(--panel)",
                            color: "var(--text-bright)",
                            fontSize: 11,
                          }}
                        >
                          Close (Esc)
                        </button>
                      </div>

                      <div className="flex-1 overflow-y-auto px-3 py-3">
                        {lastRetrieved.length === 0 ? (
                          <div className="rounded-xl border border-[var(--border)] bg-[var(--panel)] p-4 text-sm text-[var(--text)]">
                            Ask a question to generate sources.
                          </div>
                        ) : (
                          <div className="flex flex-col gap-2">
                            {lastRetrieved.map((c, i) => (
                              <button
                                key={c.id}
                                type="button"
                                onClick={() => {
                                  setShowRetrieval(false);
                                  goToRetrievedSource(c);
                                }}
                                className="hov"
                                style={{
                                  textAlign: "left",
                                  padding: "10px 12px",
                                  borderRadius: 16,
                                  border: "1px solid var(--border)",
                                  background:
                                    i === 0
                                      ? "linear-gradient(180deg, var(--primary-soft), var(--panel))"
                                      : "var(--panel)",
                                  color: "var(--text-bright)",
                                }}
                              >
                                <div className="flex items-center justify-between gap-3">
                                  <div className="min-w-0">
                                    <div className="mono text-[11px] text-[var(--text)]">
                                      [Source {i + 1}] · {c.documentName} · #{c.chunkIndex}
                                    </div>
                                  </div>
                                  {(() => {
                                    const v = chunkScore(c);
                                    const t = scoreTone(v);
                                    return (
                                      <div className="flex shrink-0 flex-col items-end gap-1">
                                        <span className={`chip ${t.chip}`} title="Semantic similarity to your question">
                                          {t.label} · {(v * 100) | 0}%
                                        </span>
                                        {useHybridSearch && (
                                          <span className="mono text-[11px] text-[var(--muted)]" title="Keyword (full-text) score">
                                            kw {c.bm25Score?.toFixed(2) ?? "—"}
                                          </span>
                                        )}
                                      </div>
                                    );
                                  })()}
                                </div>
                                <div className="mt-2 text-xs leading-relaxed text-[var(--text)]">
                                  {c.contentSnippet}
                                </div>
                              </button>
                            ))}
                          </div>
                        )}
                      </div>
                    </div>
                  </aside>
                </>
              )}
            </div>
          </div>
        )}

        {/* ═══════ CHUNK INSPECTOR ═══════ */}
        {view === VIEWS.CHUNKS && (
          <div style={{ animation: "fadeUp 0.4s ease" }}>
            <div style={S.viewHead}>
              <div>
                <h2 className="font-display text-2xl font-semibold tracking-tight text-[var(--text-bright)] md:text-3xl" style={{ marginBottom: 3 }}>Chunk Inspector</h2>
                <p className="text-sm text-[var(--text)] md:text-base">Explore and semantically search the vector store · <SearchModeBadge mode={useHybridSearch ? "hybrid" : "vector"} /></p>
              </div>
            </div>

            <div style={{ ...S.card, marginBottom: 16 }}>
              <h3 style={S.cardTitle}>🔍 {useHybridSearch ? "Hybrid" : "Semantic"} Search</h3>
              <div className="mb-2.5 flex flex-col gap-2 sm:flex-row sm:flex-wrap sm:items-center">
                <select
                  value={selectedDocForChunks || ""}
                  onChange={(e) => setSelectedDocForChunks(e.target.value || null)}
                  style={S.selectInput}
                >
                  <option value="">All Documents</option>
                  {documents.map((d) => (
                    <option key={d.id} value={d.id}>{d.name}</option>
                  ))}
                </select>
                <input
                  type="text"
                  placeholder="Search chunks…"
                  value={chunkSearchQuery}
                  onChange={(e) => setChunkSearchQuery(e.target.value)}
                  onKeyDown={(e) => e.key === "Enter" && searchChunks()}
                  style={{ ...S.input, flex: 1 }}
                />
                <button
                  onClick={searchChunks}
                  disabled={chunkSearchLoading || !chunkSearchQuery.trim()}
                  className="hov"
                  style={{ ...S.btnPri, opacity: chunkSearchLoading || !chunkSearchQuery.trim() ? 0.4 : 1 }}
                >
                  {chunkSearchLoading ? "…" : "Search"}
                </button>
              </div>

              {chunkSearchResults && (
                <div>
                  <p style={{ fontSize: 12, color: "var(--text)", marginBottom: 10 }}>
                    {chunkSearchResults.length} chunks found
                    {useHybridSearch && " · scores shown as vector% + bm25"}
                  </p>
                  {chunkSearchResults.map((c, i) => (
                    <div key={c.id} style={{
                      padding: "10px 12px", marginBottom: 6,
                      background: "var(--surface2)", borderRadius: 6,
                      borderLeft: `3px solid ${scoreTone(chunkScore(c)).color}`,
                    }}>
                      <div style={{ display: "flex", justifyContent: "space-between", marginBottom: 6 }}>
                        <span style={{ fontSize: 11, fontWeight: 600, color: "var(--accent2)" }}>
                          {c.documentName} · Chunk #{c.chunkIndex}
                        </span>
                        <span style={{ display: "flex", alignItems: "center", gap: 8 }}>
                          {useHybridSearch && (
                            <span className="mono" style={{ fontSize: 12, color: "var(--muted)" }} title="Keyword (full-text) score">
                              kw {c.bm25Score?.toFixed(2) ?? "—"}
                            </span>
                          )}
                          <span className={`chip ${scoreTone(chunkScore(c)).chip}`}>{scoreTone(chunkScore(c)).label}</span>
                        </span>
                      </div>
                      <ScoreBar score={chunkScore(c)} />
                      <div style={{ marginTop: 6, fontSize: 12, color: "var(--text-bright)", lineHeight: 1.6, fontFamily: "var(--font-mono), ui-monospace, monospace" }}>{c.content}</div>
                      <div style={{ marginTop: 4, fontSize: 12, color: "var(--text)" }}>
                        {c.content.length} chars
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>

            <div style={S.card}>
              <h3 style={S.cardTitle}>📦 All Chunks by Document</h3>
              {documents.map((doc) => {
                const docChunks = chunksByDocId[doc.id] ?? [];
                return (
                  <details
                    key={doc.id}
                    open={chunksDocExpanded[doc.id] ?? false}
                    onToggle={(e) => {
                      const isOpen = e.currentTarget.open;
                      setChunksDocExpanded((p) => ({ ...p, [doc.id]: isOpen }));
                    }}
                    style={{ marginBottom: 8 }}
                  >
                    <summary style={{ cursor: "pointer", padding: "8px 10px", background: "var(--surface2)", borderRadius: 4, fontSize: 12, fontWeight: 600, color: "var(--text-bright)", display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                      <span>{fileTypeIcon(doc.fileType)} {doc.name}</span>
                      <span style={{ fontSize: 12, color: "var(--text)", fontFamily: "var(--font-mono), ui-monospace, monospace" }}>{docChunks.length} chunks</span>
                    </summary>
                    <div style={{ padding: "8px 0" }}>
                      {docChunks.map((c, ci) => (
                        <div
                          key={c.id ?? ci}
                          data-chunk-jump={c.id}
                          style={{ padding: "6px 10px", marginBottom: 3, borderLeft: "2px solid var(--border)", fontSize: 11, color: "var(--text)", fontFamily: "var(--font-mono), ui-monospace, monospace", lineHeight: 1.4 }}
                        >
                          <span style={{ color: "var(--primary)", fontWeight: 700 }}>#{c.metadata?.chunkIndex}</span>{" "}
                          {c.text.substring(0, 200)}{c.text.length > 200 ? "…" : ""}
                        </div>
                      ))}
                    </div>
                  </details>
                );
              })}
            </div>
          </div>
        )}

        {/* ═══════ ANALYTICS ═══════ */}
        {view === VIEWS.ANALYTICS && (
          <div style={{ animation: "fadeUp 0.4s ease" }}>
            <div style={S.viewHead}>
              <div>
                <h2 className="font-display text-2xl font-semibold tracking-tight text-[var(--text-bright)] md:text-3xl" style={{ marginBottom: 3 }}>Analytics</h2>
                <p className="text-sm text-[var(--text)] md:text-base">{queryLog.length} queries logged · {documents.length} documents</p>
              </div>
            </div>

            {/* KPI Row */}
            <div className="mb-3.5 grid grid-cols-2 gap-2.5 sm:grid-cols-4">
              {[
                { label: "Documents", value: documents.length, color: "var(--primary)" },
                { label: "Total Chunks", value: totalChunks, color: "var(--accent)" },
                { label: "Queries", value: queryLog.length, color: "var(--accent2)" },
                {
                  label: "Avg Top Score",
                  value: queryStats ? (queryStats.avgScore * 100).toFixed(1) + "%" : "—",
                  color: "var(--warn)",
                },
              ].map((kpi) => (
                <div key={kpi.label} style={{ ...S.card, textAlign: "center", marginBottom: 0 }}>
                  <div style={{ fontSize: 22, fontWeight: 800, color: kpi.color, fontFamily: "var(--font-mono), ui-monospace, monospace" }}>{kpi.value}</div>
                  <div style={{ fontSize: 12, color: "var(--text)", marginTop: 2, textTransform: "uppercase", letterSpacing: "0.05em" }}>{kpi.label}</div>
                </div>
              ))}
            </div>

            <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
              {/* Chunks per document */}
              <div style={S.card}>
                <h3 style={S.cardTitle}>Chunks per Document</h3>
                {DEBUG_DISABLE_RECHARTS ? (
                  <div style={{ height: 160, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 12, color: "var(--text)" }}>
                    Charts disabled (DEBUG_DISABLE_RECHARTS)
                  </div>
                ) : (
                  <ResponsiveContainer width="100%" height={160}>
                    <BarChart data={chunkDistribution}>
                      <XAxis dataKey="name" tick={{ fontSize: 11, fill: "var(--muted)" }} />
                      <YAxis tick={{ fontSize: 11, fill: "var(--muted)" }} />
                      <Tooltip contentStyle={{ background: "var(--surface)", color: "var(--text-bright)", border: "1px solid var(--border)", borderRadius: 6, fontSize: 11 }} />
                      <Bar dataKey="chunks" fill="var(--primary)" radius={[2, 2, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                )}
              </div>

              {/* Confidence distribution */}
              <div style={S.card}>
                <h3 style={S.cardTitle}>Confidence Distribution</h3>
                {queryStats && queryStats.total > 0 ? (
                  DEBUG_DISABLE_RECHARTS ? (
                    <div style={{ height: 160, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 12, color: "var(--text)" }}>
                      Charts disabled (DEBUG_DISABLE_RECHARTS)
                    </div>
                  ) : (
                    (() => {
                      const confPieData = [
                        { name: "High", value: queryStats.confCounts.high, fill: "var(--accent)" },
                        { name: "Medium", value: queryStats.confCounts.medium, fill: "var(--warn)" },
                        { name: "Low", value: queryStats.confCounts.low, fill: "var(--danger)" },
                      ].filter((d) => d.value > 0);
                      return (
                        <>
                        <ResponsiveContainer width="100%" height={160}>
                          <PieChart>
                            <Pie
                              data={confPieData}
                              cx="50%" cy="50%" outerRadius={62}
                              dataKey="value"
                              stroke={confPieData.length > 1 ? "var(--surface)" : "none"}
                            >
                              {confPieData.map((d) => (
                                <Cell key={d.name} fill={d.fill} />
                              ))}
                            </Pie>
                            <Tooltip contentStyle={{ background: "var(--surface)", color: "var(--text-bright)", border: "1px solid var(--border)", borderRadius: 6, fontSize: 11 }} />
                          </PieChart>
                        </ResponsiveContainer>
                        <div className="mt-2 flex flex-wrap justify-center gap-2">
                          {confPieData.map((d) => (
                            <span key={d.name} className="chip" style={{ background: `color-mix(in srgb, ${d.fill} 14%, transparent)`, color: d.fill }}>
                              {d.name} · {Math.round((d.value / queryStats.total) * 100)}%
                            </span>
                          ))}
                        </div>
                        </>
                      );
                    })()
                  )
                ) : (
                  <div style={{ height: 160, display: "flex", alignItems: "center", justifyContent: "center" }}>
                    <p style={{ fontSize: 12, color: "var(--text)" }}>No queries yet</p>
                  </div>
                )}
              </div>

              {/* Retrieval scores over time */}
              {queryLog.length > 0 && (
                <div style={{ ...S.card, gridColumn: "1 / -1" }}>
                  <h3 style={S.cardTitle}>Retrieval Score per Query</h3>
                  {DEBUG_DISABLE_RECHARTS ? (
                    <div style={{ height: 120, display: "flex", alignItems: "center", justifyContent: "center", fontSize: 12, color: "var(--text)" }}>
                      Charts disabled (DEBUG_DISABLE_RECHARTS)
                    </div>
                  ) : (
                    <ResponsiveContainer width="100%" height={120}>
                      <LineChart data={queryLog.map((q, i) => ({ idx: i + 1, score: parseFloat((q.topScore * 100).toFixed(1)), mode: q.searchMode }))}>
                        <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                        <XAxis dataKey="idx" tick={{ fontSize: 11, fill: "var(--muted)" }} label={{ value: "Query #", position: "insideBottom", offset: -2, fontSize: 11, fill: "var(--muted)" }} />
                        <YAxis tick={{ fontSize: 11, fill: "var(--muted)" }} domain={[0, 100]} unit="%" />
                        <Tooltip
                          contentStyle={{ background: "var(--surface)", color: "var(--text-bright)", border: "1px solid var(--border)", borderRadius: 6, fontSize: 11 }}
                          formatter={(v) => [v + "%", "Top Score"]}
                        />
                        <Line type="monotone" dataKey="score" stroke="var(--accent)" strokeWidth={2} dot={{ r: 3, fill: "var(--accent)" }} />
                      </LineChart>
                    </ResponsiveContainer>
                  )}
                </div>
              )}
            </div>

            {/* Query Log */}
            {queryLog.length > 0 && (
              <div style={{ ...S.card, marginTop: 12 }}>
                <h3 style={S.cardTitle}>Query Log</h3>
                <div style={{ overflowX: "auto" }}>
                  <table style={{ width: "100%", borderCollapse: "collapse", fontSize: 11 }}>
                    <thead>
                      <tr>
                        {["#", "Question", "Mode", "Confidence", "Top Score", "Sources", "Time"].map((h) => (
                          <th key={h} style={{ padding: "6px 8px", textAlign: "left", color: "var(--text)", fontWeight: 700, fontSize: 12, textTransform: "uppercase", fontFamily: "var(--font-mono), ui-monospace, monospace", borderBottom: "1px solid var(--border)" }}>{h}</th>
                        ))}
                      </tr>
                    </thead>
                    <tbody>
                      {queryLog.map((q, i) => (
                        <tr key={i} style={{ borderBottom: "1px solid var(--border)" }}>
                          <td style={{ padding: "6px 8px", color: "var(--text)", fontFamily: "var(--font-mono), ui-monospace, monospace" }}>{i + 1}</td>
                          <td style={{ padding: "6px 8px", color: "var(--text-bright)", maxWidth: 240, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{q.question}</td>
                          <td style={{ padding: "6px 8px" }}><SearchModeBadge mode={q.searchMode} /></td>
                          <td style={{ padding: "6px 8px" }}><ConfBadge level={q.confidence} /></td>
                          <td style={{ padding: "6px 8px", fontFamily: "var(--font-mono), ui-monospace, monospace", color: "var(--accent)" }}>{(q.topScore * 100).toFixed(1)}%</td>
                          <td style={{ padding: "6px 8px", fontFamily: "var(--font-mono), ui-monospace, monospace", color: "var(--text)" }}>{q.sourcesUsed}</td>
                          <td style={{ padding: "6px 8px", color: "var(--text)", fontSize: 12 }}>{q.timestamp}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}

        {/* ═══════ PIPELINE CONFIG ═══════ */}
        {view === VIEWS.PIPELINE && (
          <div style={{ animation: "fadeUp 0.4s ease" }}>
            <div style={S.viewHead}>
              <div>
                <h2 className="font-display text-2xl font-semibold tracking-tight text-[var(--text-bright)] md:text-3xl" style={{ marginBottom: 3 }}>Pipeline Config</h2>
                <p className="text-sm text-[var(--text)] md:text-base">Tune chunking, retrieval, and search strategy</p>
              </div>
            </div>

            {documentsLoadErrorCard}

            <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
              <div style={S.card}>
                <h3 style={S.cardTitle}>✂️ Chunking</h3>
                <div style={{ marginBottom: 14 }}>
                  <label style={S.cfgLabel}>Chunk Size (chars)</label>
                  <input type="range" min="200" max="1500" step="50" value={chunkSize}
                    onChange={(e) => setChunkSize(Number(e.target.value))} style={{ width: "100%", accentColor: "var(--primary)" }} />
                  <div style={S.cfgVal}>{chunkSize}</div>
                </div>
                <div>
                  <label style={S.cfgLabel}>Overlap (chars)</label>
                  <input type="range" min="0" max="300" step="25" value={chunkOverlap}
                    onChange={(e) => setChunkOverlap(Number(e.target.value))} style={{ width: "100%", accentColor: "var(--primary)" }} />
                  <div style={S.cfgVal}>{chunkOverlap}</div>
                </div>
                <div style={{ marginTop: 10, padding: "8px", background: "var(--surface2)", borderRadius: 4, fontSize: 12, color: "var(--text)", lineHeight: 1.5 }}>
                  Smaller chunks = precise retrieval, less context. Larger = more context, may dilute relevance.
                </div>
              </div>

              <div style={S.card}>
                <h3 style={S.cardTitle}>🔍 Retrieval</h3>
                <div style={{ marginBottom: 14 }}>
                  <label style={S.cfgLabel}>Top-K Results</label>
                  <input type="range" min="1" max="15" step="1" value={topK}
                    onChange={(e) => setTopK(Number(e.target.value))} style={{ width: "100%", accentColor: "var(--primary)" }} />
                  <div style={S.cfgVal}>{topK}</div>
                </div>
                <div style={{ marginBottom: 14 }}>
                  <label style={S.cfgLabel}>Vector Similarity Threshold</label>
                  <input type="range" min="0" max="0.8" step="0.05" value={similarityThreshold}
                    onChange={(e) => setSimilarityThreshold(Number(e.target.value))} style={{ width: "100%", accentColor: "var(--accent)" }} />
                  <div style={S.cfgVal}>{similarityThreshold.toFixed(2)}</div>
                </div>
                <div style={{ padding: "8px", background: "var(--surface2)", borderRadius: 4, fontSize: 12, color: "var(--text)", lineHeight: 1.5 }}>
                  Applied to vector score. Chunks below threshold excluded even in hybrid mode.
                </div>
              </div>

              {/* NEW: Search Strategy card */}
              <div style={{ ...S.card, gridColumn: "1 / -1", borderColor: "color-mix(in srgb, var(--accent2) 20%, transparent)" }}>
                <h3 style={{ ...S.cardTitle, color: "var(--accent2)" }}>⚡ Search Strategy</h3>
                <div role="radiogroup" aria-label="Search strategy" className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
                  {[
                    {
                      label: "Hybrid (BM25 + Vector)",
                      value: true,
                      desc: "Reciprocal Rank Fusion combines BM25 keyword ranking with semantic vector similarity. Best for most queries — catches exact terms AND semantic meaning.",
                      best: "Recommended for production",
                    },
                    {
                      label: "Vector Only (Cosine)",
                      value: false,
                      desc: "Pure semantic search using cosine similarity on 768-dim embeddings. Better for highly conceptual queries where exact keyword matches don't matter.",
                      best: "Pure semantic queries",
                    },
                  ].map((opt) => (
                    <div
                      key={opt.label}
                      role="radio"
                      aria-checked={useHybridSearch === opt.value}
                      tabIndex={0}
                      onClick={() => setUseHybridSearch(opt.value)}
                      onKeyDown={onActivate(() => setUseHybridSearch(opt.value))}
                      style={{
                        padding: 12, borderRadius: 10, cursor: "pointer",
                        border: `1px solid ${useHybridSearch === opt.value ? "var(--accent2)" : "var(--border)"}`,
                        background: useHybridSearch === opt.value ? "color-mix(in srgb, var(--accent2) 9%, transparent)" : "var(--surface2)",
                        transition: "all 0.2s ease",
                      }}
                    >
                      <div style={{ display: "flex", gap: 8, alignItems: "center", marginBottom: 6 }}>
                        <div style={{
                          width: 12, height: 12, borderRadius: "50%",
                          border: `2px solid ${useHybridSearch === opt.value ? "var(--accent2)" : "var(--border2)"}`,
                          background: useHybridSearch === opt.value ? "var(--accent2)" : "transparent",
                          flexShrink: 0,
                        }} />
                        <span style={{ fontSize: 12, fontWeight: 700, color: "var(--text-bright)" }}>{opt.label}</span>
                      </div>
                      <p style={{ fontSize: 11, color: "var(--text)", lineHeight: 1.5, marginBottom: 6 }}>{opt.desc}</p>
                      <span style={{ fontSize: 12, fontFamily: "var(--font-mono), ui-monospace, monospace", color: "var(--accent2)" }}>{opt.best}</span>
                    </div>
                  ))}
                </div>
                {/* RRF explanation */}
                <div style={{ marginTop: 10, padding: "10px 12px", background: "var(--surface2)", borderRadius: 4, fontSize: 12, color: "var(--text)", lineHeight: 1.6, fontFamily: "var(--font-mono), ui-monospace, monospace" }}>
                  <span style={{ color: "var(--accent2)", fontWeight: 700 }}>RRF formula:</span>{" "}
                  score(d) = Σ 1/(k + rank_i(d)) where k=60 — ranks are fused across BM25 and vector rankings.
                  This is the same approach used by Elasticsearch&apos;s hybrid search.
                </div>

                {/* Advanced retrieval stages */}
                <div style={{ marginTop: 14 }}>
                  <h4 style={{ fontSize: 12, fontWeight: 700, color: "var(--text-bright)", marginBottom: 8 }}>⚙️ Advanced retrieval stages (LLM-powered)</h4>
                  <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
                    {[
                      {
                        label: "LLM Reranking",
                        checked: useRerank,
                        toggle: () => setUseRerank((v) => !v),
                        desc: "Fetches 4× more candidates, then a listwise LLM pass re-orders them for precision against your question. Adds ~1-3s latency per query.",
                        best: "Boosts context precision",
                      },
                      {
                        label: "Query Rewriting",
                        checked: useRewrite,
                        toggle: () => setUseRewrite((v) => !v),
                        desc: "An LLM expands your question with synonyms and normalized terms before embedding + BM25. The original question is still used for the answer.",
                        best: "Helps vague or short queries",
                      },
                      {
                        label: "Agent mode (corrective RAG)",
                        checked: useAgent,
                        toggle: () => setUseAgent((v) => !v),
                        desc: "A LangGraph agent splits multi-part questions into sub-searches, grades what came back, and runs one follow-up search if something is missing. Uses Top-K and hybrid; ignores reranking, rewriting and the threshold. 3–5 LLM calls per question.",
                        best: "For multi-hop & cross-document questions",
                      },
                    ].map((opt) => (
                      <div
                        key={opt.label}
                        role="checkbox"
                        aria-checked={opt.checked}
                        tabIndex={0}
                        onClick={opt.toggle}
                        onKeyDown={onActivate(opt.toggle)}
                        style={{
                          padding: 12, borderRadius: 10, cursor: "pointer",
                          border: `1px solid ${opt.checked ? "var(--accent)" : "var(--border)"}`,
                          background: opt.checked ? "color-mix(in srgb, var(--accent) 9%, transparent)" : "var(--surface2)",
                          transition: "all 0.2s ease",
                        }}
                      >
                        <div style={{ display: "flex", gap: 8, alignItems: "center", marginBottom: 6 }}>
                          <div style={{
                            width: 12, height: 12, borderRadius: 3,
                            border: `2px solid ${opt.checked ? "var(--accent)" : "var(--border2)"}`,
                            background: opt.checked ? "var(--accent)" : "transparent",
                            flexShrink: 0,
                          }} />
                          <span style={{ fontSize: 12, fontWeight: 700, color: "var(--text-bright)" }}>{opt.label}</span>
                        </div>
                        <p style={{ fontSize: 11, color: "var(--text)", lineHeight: 1.5, marginBottom: 6 }}>{opt.desc}</p>
                        <span style={{ fontSize: 12, fontFamily: "var(--font-mono), ui-monospace, monospace", color: "var(--accent)" }}>{opt.best}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              <div style={S.card}>
                <h3 style={S.cardTitle}>🧮 Embeddings</h3>
                {[
                  ["Endpoint", "POST /api/embed", "var(--primary)"],
                  ["Dimensions", "768", "var(--accent)"],
                  ["Batching", "Client → server", "var(--accent2)"],
                  ["Provider", "Your backend", "var(--warn)"],
                ].map(([k, v, c]) => (
                  <div key={k} style={{ display: "flex", justifyContent: "space-between", padding: "5px 0", borderBottom: "1px solid var(--border)", fontSize: 12 }}>
                    <span style={{ color: "var(--text)" }}>{k}</span>
                    <span style={{ color: c, fontFamily: "var(--font-mono), ui-monospace, monospace", fontWeight: 600 }}>{v}</span>
                  </div>
                ))}
              </div>

              <div style={S.card}>
                <h3 style={S.cardTitle}>✨ Generation</h3>
                {[
                  ["Endpoint", "POST /api/chat", "var(--primary)"],
                  ["Body", "{ prompt }", "var(--accent)"],
                  ["UI", "Live token stream", "var(--accent2)"],
                  ["Secrets", "Server only", "var(--warn)"],
                  ["Features", "Citations, Entities, Follow-ups", "var(--text)"],
                ].map(([k, v, c]) => (
                  <div key={k} style={{ display: "flex", justifyContent: "space-between", padding: "5px 0", borderBottom: "1px solid var(--border)", fontSize: 12 }}>
                    <span style={{ color: "var(--text)" }}>{k}</span>
                    <span style={{ color: c, fontFamily: "var(--font-mono), ui-monospace, monospace", fontWeight: 600 }}>{v}</span>
                  </div>
                ))}
              </div>

              <div style={S.card}>
                <h3 style={S.cardTitle}>🗄️ Persistence</h3>
                {[
                  ["Storage", "Supabase", "var(--primary)"],
                  ["Scope", "Your account (RLS)", "var(--accent)"],
                  ["Documents", `${documents.length} saved`, "var(--accent2)"],
                  ["Vectors", `${totalChunks} embeddings`, "var(--warn)"],
                  ["Status", dbSynced ? "✓ Synced" : "Not saved", dbSynced ? "var(--accent)" : "var(--text)"],
                ].map(([k, v, c]) => (
                  <div key={k} style={{ display: "flex", justifyContent: "space-between", padding: "5px 0", borderBottom: "1px solid var(--border)", fontSize: 12 }}>
                    <span style={{ color: "var(--text)" }}>{k}</span>
                    <span style={{ color: c, fontFamily: "var(--font-mono), ui-monospace, monospace", fontWeight: 600 }}>{v}</span>
                  </div>
                ))}
                <button onClick={() => setConfirmClearOpen(true)} className="hov" style={{ ...S.btnDanger, width: "100%", marginTop: 10, textAlign: "center" }}>
                  Clear All + Wipe Supabase
                </button>
              </div>

              <div style={{ ...S.card, gridColumn: "1 / -1", borderColor: "color-mix(in srgb, var(--primary) 20%, transparent)" }}>
                <h3 style={S.cardTitle}>📐 Pipeline Flow</h3>
                <div style={{ fontFamily: "var(--font-mono), ui-monospace, monospace", fontSize: 11, color: "var(--text)", lineHeight: 2.4, padding: "8px 0" }}>
                  <span style={{ color: "var(--accent2)" }}>PDF/TXT/MD/CSV</span>{" → "}
                  <span style={{ color: "var(--primary)" }}>Sentence Chunker</span>{" → "}
                  <span style={{ color: "var(--accent)" }}>Batch Embeddings (768d)</span>{" → "}
                  <span style={{ color: "var(--warn)" }}>Vector Store + BM25</span>{" → "}
                  <span style={{ color: "var(--accent2)" }}>Supabase</span>{" → "}
                  <span style={{ color: "var(--danger)" }}>Hybrid Search (RRF)</span>{" → "}
                  <span style={{ color: "var(--primary)" }}>Threshold Filter</span>{" → "}
                  <span style={{ color: "var(--accent)" }}>Context Assembly</span>{" → "}
                  <span style={{ color: "var(--accent2)" }}>Streaming Generation</span>
                </div>
              </div>
            </div>
          </div>
        )}

            </div>
          <footer
            className={`
              ${view === VIEWS.CHAT ? "hidden md:block" : ""}
              border-t border-[var(--border)]
              bg-[var(--surface2)]
              px-6 py-3
              text-center text-xs text-[var(--muted)]
            `}
          >
            Built by Prasanna Warad · RAGBase · Backend /api/embed + /api/chat + /api/retrieve · Hybrid BM25+Vector · Supabase pgvector
          </footer>
            </div>
          </div>
        </div>
      </div>

      {pasteOpen && <PasteDialog onSubmit={submitPastedText} onClose={() => setPasteOpen(false)} />}

      <Dialog
        open={confirmClearOpen}
        title="Clear everything?"
        description="This permanently deletes all your documents and chunks from Supabase. It cannot be undone."
        onClose={() => setConfirmClearOpen(false)}
        actions={
          <>
            <button type="button" className="hov btn-ghost" onClick={() => setConfirmClearOpen(false)}>
              Cancel
            </button>
            <button type="button" className="hov" style={S.btnDanger} onClick={clearAll}>
              Yes, delete all
            </button>
          </>
        }
      />
    </div>
  );
}

/** Owns the paste form's state so typing re-renders only this dialog, not the whole RAGBase tree. Mounted only while open, so it starts empty each time. */
function PasteDialog({ onSubmit, onClose }: { onSubmit: (name: string, text: string) => void; onClose: () => void }) {
  const [name, setName] = useState("");
  const [text, setText] = useState("");
  const canSubmit = text.trim().length > 0;
  return (
    <Dialog
      open
      title="Paste text"
      description="Add text straight to your knowledge base. It is chunked and embedded like an uploaded file."
      onClose={onClose}
      actions={
        <>
          <button type="button" className="hov btn-ghost" onClick={onClose}>
            Cancel
          </button>
          <button type="button" className="hov btn-pri" disabled={!canSubmit} style={{ opacity: canSubmit ? 1 : 0.5 }} onClick={() => onSubmit(name.trim(), text.trim())}>
            Add to knowledge base
          </button>
        </>
      }
    >
      <input value={name} onChange={(e) => setName(e.target.value)} placeholder="Name (optional)" aria-label="Document name" style={S.input} />
      <textarea
        value={text}
        onChange={(e) => setText(e.target.value)}
        placeholder="Paste your document text here…"
        aria-label="Document text"
        rows={8}
        style={{ ...S.input, resize: "vertical", minHeight: 140, lineHeight: 1.5 }}
      />
    </Dialog>
  );
}

// ══════════════════════════════════════════════════════════════
const S: Record<string, CSSProperties> = {
  sidebarTop: { padding: "16px 14px", borderBottom: "1px solid var(--border)" },
  logoRow: { display: "flex", alignItems: "center", gap: 8 },
  logoGem: { width: 30, height: 30, borderRadius: 8, background: "var(--btn-bg)", display: "flex", alignItems: "center", justifyContent: "center", color: "var(--btn-fg)", fontWeight: 850, fontSize: 14, fontFamily: "var(--font-mono), ui-monospace, monospace" },
  logoTitle: { fontFamily: "var(--font-display), Georgia, serif", fontSize: 16, fontWeight: 600, color: "var(--text-bright)", letterSpacing: "-0.01em" },
  logoSub: { fontSize: 11, color: "var(--text)" },
  sidebarNav: { padding: "10px 6px" },
  navItem: { width: "100%", display: "flex", alignItems: "center", gap: 8, padding: "9px 10px", borderRadius: 8, background: "transparent", border: "none", fontFamily: "var(--font-sans), system-ui, sans-serif", fontWeight: 600, color: "var(--text-bright)", cursor: "pointer", marginBottom: 2, textAlign: "left" },
  badge: { fontSize: 11, fontWeight: 700, padding: "1px 6px", borderRadius: 999, background: "var(--primary-soft)", color: "var(--primary-text)", fontFamily: "var(--font-mono), ui-monospace, monospace", fontVariantNumeric: "tabular-nums" },
  statItem: { display: "flex", flexDirection: "column", alignItems: "center", gap: 2 },
  sidebarFoot: { padding: "10px 6px", borderTop: "1px solid var(--border)" },
  input: { width: "100%", padding: "9px 12px", background: "var(--surface2)", border: "1px solid var(--border)", borderRadius: 10, color: "var(--text-bright)", fontSize: 12, fontFamily: "var(--font-sans), system-ui, sans-serif" },
  selectInput: { padding: "9px 10px", background: "var(--surface2)", border: "1px solid var(--border)", borderRadius: 10, color: "var(--text-bright)", fontSize: 12, fontFamily: "var(--font-mono), ui-monospace, monospace", minWidth: 140, fontVariantNumeric: "tabular-nums" },
  btnPri: { padding: "9px 16px", background: "var(--btn-bg)", border: "1px solid var(--border)", borderRadius: 12, color: "var(--btn-fg)", fontSize: 12, fontWeight: 800, fontFamily: "var(--font-sans), system-ui, sans-serif", cursor: "pointer", whiteSpace: "nowrap", boxShadow: "var(--shadow)" },
  btnOut: { padding: "9px 14px", background: "var(--panel)", border: "1px solid var(--border)", borderRadius: 12, color: "var(--text-bright)", fontSize: 12, fontWeight: 650, fontFamily: "var(--font-sans), system-ui, sans-serif", cursor: "pointer" },
  btnDanger: { padding: "9px 14px", background: "var(--danger-bg)", border: "1px solid color-mix(in srgb, var(--danger) 25%, transparent)", borderRadius: 12, color: "var(--danger)", fontSize: 11, fontWeight: 750, fontFamily: "var(--font-sans), system-ui, sans-serif", cursor: "pointer" },
  errorBar: { display: "flex", alignItems: "center", gap: 8, background: "color-mix(in srgb, var(--danger) 6%, transparent)", border: "1px solid color-mix(in srgb, var(--danger) 20%, transparent)", borderRadius: 6, padding: "8px 14px", marginBottom: 12, fontSize: 12, color: "var(--danger)" },
  card: { background: "var(--surface)", border: "1px solid var(--border)", borderRadius: 16, padding: "16px 18px", marginBottom: 10, boxShadow: "var(--shadow)" },
  cardTitle: { fontSize: 11, fontWeight: 750, color: "var(--primary-text)", textTransform: "uppercase", letterSpacing: "0.08em", fontFamily: "var(--font-mono), ui-monospace, monospace", marginBottom: 12 },
  viewHead: { display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 16, flexWrap: "wrap", gap: 10 },
  progressTrack: { height: 4, background: "var(--surface3)", borderRadius: 2, overflow: "hidden", width: "100%" },
  progressFill: { height: "100%", borderRadius: 2, background: "linear-gradient(90deg, var(--primary), var(--accent))", transition: "width 0.5s ease", animation: "progressPulse 1.5s ease infinite" },
  cfgLabel: { display: "block", fontSize: 12, fontWeight: 700, color: "var(--text)", textTransform: "uppercase", letterSpacing: "0.08em", fontFamily: "var(--font-mono), ui-monospace, monospace", marginBottom: 4 },
  cfgVal: { textAlign: "right", fontSize: 13, fontWeight: 850, color: "var(--primary-text)", fontFamily: "var(--font-mono), ui-monospace, monospace", marginTop: 2, fontVariantNumeric: "tabular-nums" },
};
