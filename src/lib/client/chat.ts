import { createEventDecoder, describeStep } from "@/lib/agent/events";
import { readJsonOnce } from "@/lib/client/http";
import type { DocSummary } from "@/lib/client/types";
import type { RetrievalResult } from "@/lib/retrievalResult";

type ChatApiResponse =
  | { mode: "text"; text: string }
  | ({ mode: "summary" } & DocSummary);

/** JSON responses only (e.g. document summary). RAG chat uses streaming text from /api/chat. */
export async function fetchChatJson(prompt: string): Promise<ChatApiResponse> {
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
export async function consumeRagChatResponse(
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
export async function consumeAgentResponse(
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

// Parse streamed response into answer + metadata
type StreamMetadata = {
  confidence?: string;
  sources_used?: number[];
  key_entities?: string[];
  follow_up_questions?: string[];
};

export function parseStreamedResponse(fullText: string) {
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
