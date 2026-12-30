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

export type ChatMessage =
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
      searchMode: SearchMode;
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
      searchMode: SearchMode;
      timestamp: string;
      streamText?: string;
      agentSteps?: string[];
    };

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
