import Groq from "groq-sdk";
import { abortWhileOpening } from "./abort";
import { markProviderError } from "./logger";
import type { LlmPrompt } from "./llmSecurity/prompt";

// Overridable because Groq free-tier token budgets are per-model — switching
// models is the only way to keep working after one model's daily quota is spent.
const MODEL = process.env.GROQ_MODEL?.trim() || "llama-3.3-70b-versatile";

export function groqModelName(): string {
  return MODEL;
}

function getApiKey(): string {
  const key = process.env.GROQ_API_KEY;
  if (!key?.trim()) {
    throw new Error("GROQ_API_KEY is not configured");
  }
  return key.trim();
}

function getClient(): Groq {
  // logLevel off: the SDK otherwise prints raw response data it cannot parse.
  return new Groq({ apiKey: getApiKey(), logLevel: "off" });
}

/** Mark everything that can carry provider text; see markProviderError. */
const fromProvider = (e: unknown) => markProviderError(e, { provider: "groq", model: MODEL });
const rethrow = (e: unknown): never => {
  throw fromProvider(e);
};

/** `signal`: stop waiting, and stop the SDK's own retries, when the client leaves. */
type GenerateOptions = { temperature?: number; maxOutputTokens?: number; signal?: AbortSignal };

const toMessages = (prompt: LlmPrompt) => [
  { role: "system" as const, content: prompt.system },
  { role: "user" as const, content: prompt.user },
];

/**
 * Text generation via Groq (Llama 3.3 70B).
 */
export async function generateText(
  prompt: LlmPrompt,
  options?: GenerateOptions
): Promise<string> {
  const groq = getClient();
  const completion = await groq.chat.completions.create({
    model: MODEL,
    messages: toMessages(prompt),
    temperature: options?.temperature ?? 0.3,
    max_completion_tokens: options?.maxOutputTokens ?? 3000,
  }, { signal: options?.signal }).catch(rethrow);
  return completion.choices[0]?.message?.content ?? "";
}

/**
 * Streaming chat: returns UTF-8 text delta chunks (same shape as {@link openGeminiChatTextStream}).
 */
export async function openGroqChatTextStream(
  prompt: LlmPrompt,
  options?: GenerateOptions
): Promise<ReadableStream<Uint8Array>> {
  const groq = getClient();
  const stream = await abortWhileOpening(options?.signal, (signal) =>
    groq.chat.completions.create({
      model: MODEL,
      messages: toMessages(prompt),
      temperature: options?.temperature ?? 0.3,
      max_completion_tokens: options?.maxOutputTokens ?? 3000,
      stream: true,
    }, { signal })
  ).catch(rethrow);

  const encoder = new TextEncoder();
  let cancelled = false;
  return new ReadableStream<Uint8Array>({
    async start(controller) {
      try {
        for await (const chunk of stream) {
          const delta = chunk.choices[0]?.delta?.content ?? "";
          if (delta && !cancelled) controller.enqueue(encoder.encode(delta));
        }
        if (!cancelled) controller.close();
      } catch (e) {
        if (!cancelled) controller.error(fromProvider(e));
      }
    },
    // Client went away: abort the request, even if Groq is currently sending nothing.
    cancel() {
      cancelled = true;
      stream.controller.abort();
    },
  });
}
