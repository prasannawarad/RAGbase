import { generateText as generateGroq } from "@/lib/groq";
import { generateText as generateGemini } from "@/lib/gemini";
import { isolatedPrompt } from "@/lib/llmSecurity/prompt";
import { logger } from "@/lib/logger";
import type { VectorDoc } from "@/lib/vectorStore";

/** How many candidates to pull from first-stage retrieval when reranking. */
export function rerankCandidateCount(topK: number): number {
  return Math.max(topK * 4, 20);
}

const MAX_PASSAGE_CHARS = 600;
/** Reasoning models spend hidden tokens first and return nothing under a small cap. */
const LLM_OPTIONS = { temperature: 0, maxOutputTokens: 1024 };

const RERANK_INSTRUCTIONS = `You are a retrieval reranker. Rank the user's numbered passages by how useful each is for answering the question. Judge only relevance to THIS question; ignore writing quality.

Respond ONLY with JSON listing ALL passage indices from most to least relevant:
{"ranking": [3, 0, 7, ...]}`;

/**
 * Listwise LLM rerank: first-stage retrieval optimizes recall (many
 * candidates), the LLM re-orders for precision against the original question.
 * Falls back to the incoming order on any provider or parse failure.
 */
export async function rerankDocs(
  query: string,
  docs: VectorDoc[],
  topK: number
): Promise<VectorDoc[]> {
  if (docs.length <= topK) return docs.slice(0, topK);

  const prompt = isolatedPrompt(
    RERANK_INSTRUCTIONS,
    (quote, ask) =>
      `Question:\n${ask(query)}\n\nPassages:\n` +
      docs.map((d, i) => `[${i}]\n${quote(d.text.slice(0, MAX_PASSAGE_CHARS))}`).join("\n\n") +
      "\n\nRespond ONLY with the JSON."
  );

  let raw: string;
  try {
    raw = await generateGroq(prompt, LLM_OPTIONS);
  } catch {
    try {
      raw = await generateGemini(prompt, LLM_OPTIONS);
    } catch (err) {
      logger.warn("rerank skipped: all providers failed", { err });
      return docs.slice(0, topK);
    }
  }

  try {
    const cleaned = raw.replace(/```json|```/g, "").trim();
    const parsed = JSON.parse(cleaned) as { ranking?: unknown };
    if (!Array.isArray(parsed.ranking)) throw new Error("no ranking");

    const seen = new Set<number>();
    const ordered: VectorDoc[] = [];
    for (const idx of parsed.ranking) {
      if (typeof idx === "number" && Number.isInteger(idx) && idx >= 0 && idx < docs.length && !seen.has(idx)) {
        seen.add(idx);
        ordered.push(docs[idx]);
      }
    }
    // Any indices the model dropped keep their first-stage order at the tail.
    docs.forEach((d, i) => {
      if (!seen.has(i)) ordered.push(d);
    });
    return ordered.slice(0, topK);
  } catch {
    logger.warn("rerank skipped: unusable model output");
    return docs.slice(0, topK);
  }
}
