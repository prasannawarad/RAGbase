import type { RetrievalResult } from "@/lib/retrievalResult";

export type SearchMode = "hybrid" | "vector";

export type StoredDocument = {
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

export type ProcessLogEntry = { time: string; msg: string };

export type UserMessage = { role: "user"; text: string; timestamp: string };

export type StreamingMessage = {
  id: string;
  role: "assistant";
  streaming: true;
  streamText: string;
  searchMode: SearchMode;
  timestamp: string;
  /** Agent mode only: one line per finished graph step. */
  agentSteps?: string[];
};

export type FinalMessage = {
  id: string;
  role: "assistant";
  streaming: false;
  text: string;
  confidence: string;
  sourcesUsed: number[];
  keyEntities: string[];
  followUps: string[];
  retrievedChunks: RetrievalResult[];
  searchMode: SearchMode;
  timestamp: string;
  agentSteps?: string[];
};

export type ChatMessage = UserMessage | StreamingMessage | FinalMessage;

export type QueryLogEntry = {
  question: string;
  timestamp: string;
  confidence: string;
  topScore: number;
  sourcesUsed: number;
  chunksSearched: number;
  searchMode: SearchMode;
};

export type DocSummary = {
  summary: string;
  topics?: string[];
  key_entities?: string[];
  sentiment?: string;
  complexity?: string;
};
