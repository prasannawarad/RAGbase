import { generateText as generateGroq } from "@/lib/groq";
import { generateText as generateGemini } from "@/lib/gemini";
import { LIMITS } from "@/lib/api/schemas";
import { isolatedPrompt } from "@/lib/llmSecurity/prompt";
import { logger } from "@/lib/logger";

/** Reasoning models spend hidden tokens first and return nothing under a small cap. */
const LLM_OPTIONS = { temperature: 0, maxOutputTokens: 1024 };

const REWRITE_INSTRUCTIONS = `You optimize search queries for a document retrieval system that combines semantic embeddings with BM25 keyword matching.

Rewrite the user's question into ONE self-contained search query:
- Keep every named entity, number, and technical term exactly as written
- Expand abbreviations and add 2-4 close synonyms for the key concepts
- Drop filler words ("please", "can you tell me")
- Do NOT answer the question or add facts not implied by it

Respond ONLY with JSON: {"query": "rewritten search query"}`;

/**
 * Rewrite a user question into a self-contained search query optimized for
 * embedding + BM25 retrieval (expanded synonyms, preserved entities).
 * Falls back to the original query on any provider or parse failure, so
 * enabling rewrite can never break retrieval.
 */
export async function rewriteQuery(query: string): Promise<string> {
  const prompt = isolatedPrompt(REWRITE_INSTRUCTIONS, (_quote, ask) => `User question:\n${ask(query)}\n\nRespond ONLY with the JSON.`);

  let raw: string;
  try {
    raw = await generateGroq(prompt, LLM_OPTIONS);
  } catch {
    try {
      raw = await generateGemini(prompt, LLM_OPTIONS);
    } catch (err) {
      logger.warn("query rewrite skipped: all providers failed", { err });
      return query;
    }
  }

  try {
    const cleaned = raw.replace(/```json|```/g, "").trim();
    const parsed = JSON.parse(cleaned) as { query?: unknown };
    if (typeof parsed.query === "string" && parsed.query.trim().length > 0) {
      return parsed.query.trim().slice(0, LIMITS.query);
    }
  } catch {
    // fall through to original
  }
  logger.warn("query rewrite skipped: unusable model output");
  return query;
}
