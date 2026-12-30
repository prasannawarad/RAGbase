import type { ChatMessage } from "@/lib/client/types";
import type { RetrievalResult } from "@/lib/retrievalResult";

/** The visible text of any message, including one still streaming. */
export const messageText = (m: ChatMessage): string =>
  m.role === "user" ? m.text : (m.streaming ? m.streamText : m.text) || "";

/** One-shot RAG prompt: answer first (streams live), then a metadata block the UI hides and parses. */
export function buildRagPrompt(
  question: string,
  results: RetrievalResult[],
  history: ChatMessage[],
  useHybrid: boolean
): string {
  const contextBlock = results
    .map(
      (c, i) =>
        `[Source ${i + 1}] (from: ${c.documentName}, chunk ${c.chunkIndex}; ` +
        (useHybrid
          ? `vector: ${((c.vectorScore ?? 0) * 100).toFixed(1)}%, bm25: ${c.bm25Score?.toFixed(2) || "N/A"}`
          : `relevance: ${((c.score ?? 0) * 100).toFixed(1)}%`) +
        `)\n${c.content}`
    )
    .join("\n\n");
  const historyBlock = history.length
    ? "\nRecent conversation:\n" + history.map((m) => `${m.role}: ${messageText(m)}`).join("\n") + "\n"
    : "";

  return `You are RAGBase, a document intelligence assistant. Answer using ONLY the retrieved context.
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
}

export function buildSummaryPrompt(text: string): string {
  return `Summarize this document concisely. Respond ONLY in JSON:
{"summary": "2-3 sentence summary", "topics": ["topic1","topic2","topic3"], "key_entities": ["entity1","entity2"], "sentiment": "positive|neutral|negative", "complexity": "basic|intermediate|advanced"}

Document (first 3000 chars):
${text.substring(0, 3000)}`;
}
