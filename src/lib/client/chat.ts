import { createEventDecoder, describeStep } from "@/lib/agent/events";
import { readJsonOnce } from "@/lib/client/http";
import type { ChatTurn } from "@/lib/client/prompts";
import type { DocSummary, FinalMessage, StreamingMessage } from "@/lib/client/types";
import { parseAnswerMetadata } from "@/lib/llmSecurity/metadata";
import type { RetrievalResult } from "@/lib/retrievalResult";

/** What /api/chat answers from: the server loads these chunks and numbers them [Source N] in this order. */
export type ChatQuestion = { question: string; chunkIds: string[]; history: ChatTurn[] };

/** What /api/chat answers, with status 200, when no model could summarize. It is a failure, not a summary. */
const SUMMARY_UNAVAILABLE = "Summary unavailable. Please try again later.";

/** Document summary: plain JSON. RAG chat uses streaming text from the same endpoint. */
export async function fetchSummary(documentId: string): Promise<DocSummary> {
  let res: Response;
  try {
    res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "summary", documentId }),
    });
  } catch (e) {
    console.error("[API /api/chat] (JSON) network:", e);
    throw new Error(e instanceof Error ? e.message : "Network error");
  }
  const { parsed: data, parseError } = await readJsonOnce<{ error?: string; mode?: string } & DocSummary>(res);
  if (parseError || data === null) {
    console.error("[API /api/chat] (JSON) invalid JSON", res.status);
    throw new Error(`Chat request failed (${res.status})`);
  }
  if (!res.ok) {
    const msg = data.error || `Chat API error (${res.status})`;
    console.error("[API /api/chat] (JSON)", res.status, msg);
    throw new Error(msg);
  }
  if (data.mode !== "summary") throw new Error("Unexpected summary response");
  if (data.summary === SUMMARY_UNAVAILABLE) throw new Error("the AI models did not answer. Please try again in a moment.");
  const { mode: _mode, ...summary } = data;
  return summary;
}

/** The part of a raw answer the user sees: the trailing metadata block is hidden, even half-written. */
const visibleText = (raw: string) => raw.replace(/<metadata>[\s\S]*$/, "").trim();
/** The same for a stream that goes on: what may be the start of the block ("<metad") waits for its next characters. */
const streamedText = (raw: string) => visibleText(raw).replace(/\s*<[a-z]*$/, "");

/** A response that ended without any answer text is a failure, however cleanly it closed. */
const NO_ANSWER = "The server returned no answer. Please try again.";

const DEFAULT_METADATA = `<metadata>{"confidence":"medium","sources_used":[],"key_entities":[],"follow_up_questions":[]}</metadata>`;

/** Make sure a streamed answer ends in one complete metadata block, whatever the stream delivered. */
function withMetadata(raw: string, interrupted: boolean): string {
  if (raw.includes("</metadata>")) return raw.trim();
  // A cut can also land inside the opening tag ("<metad"), which visibleText wouldn't recognise.
  const text = interrupted ? streamedText(raw) : visibleText(raw);
  return `${text}\n\n${DEFAULT_METADATA}`;
}

/**
 * RAG chat: reads Gemini stream (text/plain) or JSON fallback ({ mode: "text", text }).
 * Aborting `signal` stops the server's LLM call and rejects with the abort reason: cancelled is not interrupted.
 * Calls onDelta with visible text (metadata block hidden while streaming). If the stream breaks after some
 * text arrived, that text is kept and marked `interrupted`; a response with no text throws, however it ended.
 */
export async function consumeRagChatResponse(
  ask: ChatQuestion,
  onDelta: (displayText: string) => void,
  signal?: AbortSignal
): Promise<{ raw: string; interrupted: boolean }> {
  let res: Response;
  try {
    res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode: "answer", ...ask }),
      signal,
    });
  } catch (e) {
    signal?.throwIfAborted();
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
    let interrupted = false;
    try {
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        raw += decoder.decode(value, { stream: true });
        onDelta(streamedText(raw));
      }
    } catch (e) {
      signal?.throwIfAborted();
      console.error("[API /api/chat] stream read failed:", e);
      if (!visibleText(raw)) throw new Error(e instanceof Error ? e.message : "Chat stream interrupted");
      interrupted = true;
    } finally {
      reader.releaseLock();
    }
    if (!visibleText(raw)) throw new Error(NO_ANSWER);
    return { raw: withMetadata(raw, interrupted), interrupted };
  }

  const { parsed: data, parseError } = await readJsonOnce<{ error?: string; mode?: string; text?: string }>(res);
  if (parseError || data === null) {
    console.error("[API /api/chat] invalid JSON (non-stream)", res.status);
    throw new Error(`Invalid chat response (${res.status})`);
  }
  if (data.mode === "text" && typeof data.text === "string") {
    if (!visibleText(data.text)) throw new Error(NO_ANSWER);
    onDelta(visibleText(data.text));
    return { raw: data.text, interrupted: false };
  }
  console.error("[API /api/chat] unexpected shape", data);
  throw new Error("Unexpected chat response");
}

/**
 * Agent mode: POST /api/agent streams NDJSON events (src/lib/agent/events.ts). The server owns
 * retrieval, so the chunks the answer cites arrive as a `context` event. A complete answer ends with `done`;
 * text followed by `error`, a broken connection or silence is kept and marked `interrupted`; no text throws.
 */
export async function consumeAgentResponse(
  body: { question: string; topK: number; useHybrid: boolean; history: ChatTurn[] },
  on: { step: (line: string) => void; context: (c: RetrievalResult[]) => void; delta: (displayText: string) => void },
  signal?: AbortSignal
): Promise<{ raw: string; context: RetrievalResult[]; interrupted: boolean }> {
  let res: Response;
  try {
    res = await fetch("/api/agent", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    });
  } catch (e) {
    signal?.throwIfAborted();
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
  let completed = false;
  const decoder = createEventDecoder((e) => {
    if (e.type === "step") on.step(describeStep(e.step));
    else if (e.type === "context") {
      context = e.results;
      on.context(e.results);
    } else if (e.type === "delta") {
      raw += e.text;
      on.delta(streamedText(raw));
    } else if (e.type === "error") failure = e.message;
    else if (e.type === "done") completed = true;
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
    signal?.throwIfAborted();
    console.error("[API /api/agent] stream read failed:", e);
    failure = e instanceof Error ? e.message : "Agent stream interrupted";
  } finally {
    reader.releaseLock();
  }
  if (!visibleText(raw)) throw new Error(failure ?? NO_ANSWER);
  const interrupted = !completed;
  return { raw: withMetadata(raw, interrupted), context, interrupted };
}

/** What stays in the conversation when the user stops an answer: the text so far and the sources already found. */
export const stoppedMessage = (
  { streamText, ...draft }: Omit<StreamingMessage, "role" | "streaming">,
  retrievedChunks: RetrievalResult[]
): FinalMessage => ({
  ...draft,
  role: "assistant",
  streaming: false,
  stopped: true,
  text: streamText,
  confidence: "",
  sourcesUsed: [],
  keyEntities: [],
  followUps: [],
  retrievedChunks,
});

/** Split a finished answer into its text and its (validated) metadata block. */
export function parseStreamedResponse(fullText: string) {
  const metaMatch = fullText.match(/<metadata>([\s\S]*?)<\/metadata>/);
  const answer = fullText.replace(/<metadata>[\s\S]*?<\/metadata>/, "").trim();
  return { answer, metadata: parseAnswerMetadata(metaMatch?.[1] ?? "") };
}
