import type { DocumentListItem } from "@/lib/api/documents";
import type { RetrievalResult } from "@/lib/retrievalResult";

export type SearchMode = "hybrid" | "vector";

/** Document metadata as listed by GET /api/documents: a short `preview`, never the full text. */
export type StoredDocument = DocumentListItem;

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
  /** The stream broke off after some text: the answer may be incomplete. */
  interrupted?: boolean;
  /** The user pressed Stop: `text` is what had been written by then, possibly nothing. */
  stopped?: boolean;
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
