import { NextResponse } from "next/server";
import { generateText as generateGroq, openGroqChatTextStream, groqModelName } from "@/lib/groq";
import { generateText as generateGemini, openGeminiChatTextStream, GEMINI_TEXT_MODEL } from "@/lib/gemini";
import { startTrace, flushTraces, tapTextStream } from "@/lib/observability";
import { guardDailyBudget, guardRequest, guardUser } from "@/lib/apiGuard";
import { requireUser } from "@/lib/auth";
import { apiError, parseBody, withRoute } from "@/lib/api/http";
import { reportError } from "@/lib/errorReporting";
import { addLogFields, deferCompletion, logger, markProviderError, setLogUser } from "@/lib/logger";
import { chatSchema } from "@/lib/api/schemas";
import { getDocument } from "@/lib/api/documents";
import { buildAnswerPrompt, buildSummaryPrompt, FIXED_ANSWERS, hasText } from "@/lib/llmSecurity/answer";
import { answerFilterFor, filterCounts, filterTextStream, linkRemover } from "@/lib/llmSecurity/answerFilter";
import { parseSummary } from "@/lib/llmSecurity/metadata";
import { loadSources } from "@/lib/llmSecurity/sources";

const GROQ_MODEL = groqModelName();

/** Per-user daily cap on LLM generations; env-tunable. */
function dailyLimit(envName: string, fallback: number): number {
  const n = Number(process.env[envName]);
  return Number.isFinite(n) && n > 0 ? n : fallback;
}
const GEMINI_MODEL = GEMINI_TEXT_MODEL;

const providerOf = (model: string) => (model === GEMINI_MODEL ? "gemini" : "groq");

const FALLBACK_SUMMARY = {
  mode: "summary" as const,
  summary: "Summary unavailable. Please try again later.",
  topics: ["N/A"],
  key_entities: [],
  sentiment: "neutral",
  complexity: "intermediate",
};

const EMPTY_DOCUMENT_SUMMARY = { ...FALLBACK_SUMMARY, summary: "This document contains no text to summarize.", topics: [], complexity: "basic" };

function jsonTextFromCompletion(text: string) {
  const trimmed = text.trim();
  if (!trimmed) {
    return NextResponse.json({ mode: "text", text: FIXED_ANSWERS.unavailable });
  }
  let out = trimmed;
  if (!out.includes("<metadata>")) {
    out += `\n\n<metadata>{"confidence":"medium","sources_used":[],"key_entities":[],"follow_up_questions":[]}</metadata>`;
  }
  return NextResponse.json({ mode: "text", text: out });
}

const streamHeaders = {
  "Content-Type": "text/plain; charset=utf-8",
  "Cache-Control": "no-store",
  "X-Chat-Stream": "1",
} as const;

/**
 * Body (`chatSchema`):
 * - { mode: "answer", question, chunkIds, history? } → streaming text/plain (UTF-8 deltas) with X-Chat-Stream: 1,
 *   or JSON fallback { mode: "text", text }. `[Source N]` is the N-th chunk id.
 * - { mode: "summary", documentId } → { mode: "summary", ... } (JSON, non-streaming)
 *
 * The server loads the text (as the caller, under RLS) and writes the prompt; there is no raw-prompt path.
 */
async function chat(req: Request) {
  // LLM generation is the most expensive call — cap it tightest.
  const blocked = await guardRequest(req, { name: "chat", limit: 20 });
  if (blocked) return blocked;
  // Burns LLM / embedding quota — signed-in users only.
  const auth = await requireUser(req);
  if (!auth.ok) return auth.response;
  setLogUser(auth.user.id);
  const perUser =
    (await guardUser(auth.user.id, { name: "chat", limit: 20 })) ??
    (await guardDailyBudget(auth.user.id, "chat", dailyLimit("DAILY_CHAT_LIMIT", 300)));
  if (perUser) return perUser;
  const parsed = await parseBody(req, chatSchema);
  if (!parsed.ok) return parsed.response;
  const input = parsed.data;
  /** Every provider call gets the client's signal, and every fallback step first checks that somebody still waits for it. */
  const { signal } = req;

  try {
    if (input.mode === "summary") {
      const document = await getDocument(auth.supabase, input.documentId);
      if (!document) return apiError(404, "not_found", "Document not found");
      if (!document.text.trim()) {
        addLogFields({ provider: "none", mode: "summary" });
        return NextResponse.json(EMPTY_DOCUMENT_SUMMARY);
      }
      const prompt = buildSummaryPrompt(document.text);
      const trace = startTrace("chat-summary", { input: { prompt }, tags: ["summary"] });
      let raw: string;
      let model = GROQ_MODEL;
      const gen = trace?.generation({
        name: "summary",
        input: prompt,
        model,
        modelParameters: { temperature: 0.4, max_tokens: 3000 },
      });
      try {
        raw = await generateGroq(prompt, { temperature: 0.4, maxOutputTokens: 3000, signal });
      } catch (groqErr) {
        signal.throwIfAborted();
        logger.warn("summary: groq failed", { err: groqErr });
        try {
          model = GEMINI_MODEL;
          raw = await generateGemini(prompt, { temperature: 0.4, maxOutputTokens: 3000, signal });
        } catch (e) {
          signal.throwIfAborted();
          void reportError("summary: all providers failed", e);
          addLogFields({ provider: "fallback", mode: "summary" });
          gen?.end({ output: null, level: "ERROR", statusMessage: "all providers failed" });
          await flushTraces();
          return NextResponse.json(FALLBACK_SUMMARY);
        }
      }
      gen?.end({ output: raw, model });
      addLogFields({ provider: providerOf(model), model, mode: "summary" });
      const summary = parseSummary(raw, linkRemover([document.text]));
      trace?.update({ output: summary ?? { error: "unparseable summary" } });
      await flushTraces();
      return NextResponse.json(summary ? { mode: "summary", ...summary } : FALLBACK_SUMMARY);
    }

    const sources = await loadSources(auth.supabase, input.chunkIds);
    // Fewer than asked for: deleted chunks, ids the caller can't read, or a context over the size limit.
    if (sources.length < input.chunkIds.length) addLogFields({ sourcesMissing: input.chunkIds.length - sources.length });
    if (!hasText(sources)) {
      addLogFields({ provider: "none", mode: "stream" });
      return new Response(input.chunkIds.length && !sources.length ? FIXED_ANSWERS.sourcesGone : FIXED_ANSWERS.nothingFound, { headers: streamHeaders });
    }
    const prompt = buildAnswerPrompt(input.question, sources, input.history);
    const filter = answerFilterFor(sources, input.question);
    const trace = startTrace("chat-rag", { input: { prompt }, tags: ["rag"] });

    const streamResponse = (stream: ReadableStream<Uint8Array>, model: string) => {
      const gen = trace?.generation({
        name: "rag-answer",
        input: prompt,
        model,
        modelParameters: { temperature: 0.3, max_tokens: 3000 },
      });
      const finish = deferCompletion();
      const tapped = tapTextStream(filterTextStream(stream, filter), async ({ text, outcome, bytes, error }) => {
        finish({ provider: providerOf(model), model, mode: "stream", outcome, bytes, ...filterCounts(filter) });
        if (outcome === "error") {
          void reportError("chat stream failed mid-response", markProviderError(error, { provider: providerOf(model), model }));
        }
        if (!trace) return;
        gen?.end({ output: text, ...(outcome !== "completed" && { level: "WARNING", statusMessage: outcome }) });
        trace.update({ output: { text, streamed: true, model, outcome } });
        await flushTraces();
      }, signal);
      return new Response(tapped, { headers: streamHeaders });
    };

    const checked = (text: string) => filter.push(text) + filter.end();

    const traceCompletion = async (text: string, model: string) => {
      addLogFields({ provider: providerOf(model), model, mode: "text", ...filterCounts(filter) });
      if (!trace) return;
      trace.generation({
        name: "rag-answer",
        input: prompt,
        model,
        modelParameters: { temperature: 0.3, max_tokens: 3000 },
        output: text,
        endTime: new Date(),
      });
      trace.update({ output: { text, streamed: false, model } });
      await flushTraces();
    };

    const answerOptions = { temperature: 0.3, maxOutputTokens: 3000, signal };
    signal.throwIfAborted();
    try {
      const stream = await openGroqChatTextStream(prompt, answerOptions);
      return streamResponse(stream, GROQ_MODEL);
    } catch (groqStreamErr) {
      signal.throwIfAborted();
      logger.warn("groq stream failed", { err: groqStreamErr });
      try {
        const stream = await openGeminiChatTextStream(prompt, answerOptions);
        return streamResponse(stream, GEMINI_MODEL);
      } catch (geminiStreamErr) {
        signal.throwIfAborted();
        logger.warn("gemini stream failed", { err: geminiStreamErr });
        try {
          const text = checked(await generateGroq(prompt, answerOptions));
          await traceCompletion(text, GROQ_MODEL);
          return jsonTextFromCompletion(text);
        } catch (groqTextErr) {
          signal.throwIfAborted();
          logger.warn("groq generateText failed", { err: groqTextErr });
          try {
            const text = checked(await generateGemini(prompt, answerOptions));
            await traceCompletion(text, GEMINI_MODEL);
            return jsonTextFromCompletion(text);
          } catch (geminiTextErr) {
            signal.throwIfAborted();
            void reportError("chat: all providers failed", geminiTextErr);
            addLogFields({ provider: "fallback", mode: "text" });
            trace?.update({ output: { error: "all providers failed" } });
            await flushTraces();
            return NextResponse.json({ mode: "text", text: FIXED_ANSWERS.unavailable });
          }
        }
      }
    }
  } catch (e) {
    if (signal.aborted) {
      deferCompletion()({ outcome: "aborted", mode: input.mode === "summary" ? "summary" : "stream" });
      await flushTraces();
      return new Response(null, { status: 499 }); // nobody receives it
    }
    void reportError("chat request failed", e);
    return apiError(500, "internal_error", "Chat request failed");
  }
}

export const POST = withRoute("/api/chat", chat);
