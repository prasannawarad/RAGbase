import { buildAgentGraph, type AgentDeps, type AgentStateType } from "@/lib/agent/graph";
import { selectContext } from "@/lib/agent/prompts";
import { encodeEvent, type AgentEvent } from "@/lib/agent/events";
import { generateText as generateGroq, openGroqChatTextStream, groqModelName } from "@/lib/groq";
import { generateText as generateGemini, openGeminiChatTextStream, GEMINI_TEXT_MODEL } from "@/lib/gemini";
import { hybridSearchDb, vectorSearch } from "@/lib/search";
import { vectorDocsToRetrievalResults } from "@/lib/vectorDocsToRetrieval";
import { embedQueryCached } from "@/lib/embedCache";
import { startTrace, flushTraces } from "@/lib/observability";
import { guardDailyBudget, guardRequest, guardUser } from "@/lib/apiGuard";
import { requireUser } from "@/lib/auth";
import { apiError, parseBody, withRoute } from "@/lib/api/http";
import { reportError } from "@/lib/errorReporting";
import { deferCompletion, logger, markProviderError, setLogUser } from "@/lib/logger";
import { agentSchema } from "@/lib/api/schemas";
import { buildAnswerPrompt, FIXED_ANSWERS, fitContext, hasText, numberSources } from "@/lib/llmSecurity/answer";
import { createAnswerFilter } from "@/lib/llmSecurity/answerFilter";
import type { LlmPrompt } from "@/lib/llmSecurity/prompt";

/**
 * POST /api/agent — corrective-RAG agent (see `src/lib/agent/graph.ts`).
 *
 * Body: { question, topK?, useHybrid?, filterDocumentId?, history?, answer? }
 * Response: `application/x-ndjson` event stream (`src/lib/agent/events.ts`). Errors that happen
 * before streaming starts use the normal `{ error, code }` JSON contract.
 *
 * Costs 2–4 small LLM calls + 1 answer per question (vs 1 for /api/chat), so it shares the
 * chat daily budget and has a tighter per-minute limit.
 */

export const runtime = "nodejs";

const providerOf = (model: string) =>
  model === "fallback" ? "fallback" : model === GEMINI_TEXT_MODEL ? "gemini" : "groq";

function dailyLimit(envName: string, fallback: number): number {
  const n = Number(process.env[envName]);
  return Number.isFinite(n) && n > 0 ? n : fallback;
}

async function agent(req: Request) {
  const blocked = await guardRequest(req, { name: "agent", limit: 10 });
  if (blocked) return blocked;
  const auth = await requireUser(req);
  if (!auth.ok) return auth.response;
  const { supabase, user } = auth;
  setLogUser(user.id);
  const perUser =
    (await guardUser(user.id, { name: "agent", limit: 10 })) ??
    (await guardDailyBudget(user.id, "chat", dailyLimit("DAILY_CHAT_LIMIT", 300)));
  if (perUser) return perUser;
  const parsed = await parseBody(req, agentSchema);
  if (!parsed.ok) return parsed.response;

  const { question, history = [] } = parsed.data;
  const topK = parsed.data.topK ?? 5;
  const useHybrid = parsed.data.useHybrid ?? false;
  const filterDocumentId = parsed.data.filterDocumentId ?? null;
  const wantAnswer = parsed.data.answer ?? true;
  const groqModel = groqModelName();

  const trace = startTrace("agent", {
    input: { question, topK, useHybrid, filterDocumentId },
    tags: ["agent", useHybrid ? "hybrid" : "vector"],
  });
  let llmCalls = 0;
  let failedSearches = 0;
  let droppedCitations = 0;

  // Set when the client disconnects: stop writing, and stop spending LLM quota. Provider calls in flight are
  // cancelled. The graph runs on to its next step, so every call it makes checks this first; its nodes fail
  // open on the throw.
  const abort = new AbortController();

  const deps: AgentDeps = {
    // Embedding failure throws (counted as a failed search) instead of falling back to mock
    // vectors: near-random context would look like a confident answer.
    search: async (query) => {
      abort.signal.throwIfAborted();
      // The graph swallows failed searches, so record them here or an outage is invisible.
      // Code and stage only: the message can quote the query.
      let stage = "embedding";
      try {
        const { embedding } = await embedQueryCached(query);
        abort.signal.throwIfAborted();
        stage = "database";
        const docs = useHybrid
          ? await hybridSearchDb(supabase, query, embedding, topK, filterDocumentId)
          : await vectorSearch(supabase, embedding, topK, filterDocumentId);
        return await vectorDocsToRetrievalResults(supabase, docs);
      } catch (e) {
        if (abort.signal.aborted) throw e;
        failedSearches++;
        const code = (e as { cause?: { code?: string } } | null)?.cause?.code;
        // Embedding errors are provider errors, so only status and code are serialized.
        const err = stage === "embedding" ? markProviderError(e, { provider: "gemini" }) : undefined;
        logger.warn("agent search failed", { stage, code, err });
        throw e;
      }
    },
    llm: async (name, prompt) => {
      abort.signal.throwIfAborted();
      llmCalls++;
      // 1024, not ~300: reasoning models (GROQ_MODEL=openai/gpt-oss-*) spend hidden reasoning
      // tokens first and return EMPTY content when the cap is hit (seen in UAT). Tokens are
      // billed as used, so the higher cap costs nothing on non-reasoning models.
      const parameters = { temperature: 0, maxOutputTokens: 1024 };
      const opts = { ...parameters, signal: abort.signal };
      const gen = trace?.generation({ name, input: prompt, model: groqModel, modelParameters: parameters });
      try {
        const out = await generateGroq(prompt, opts);
        if (!out.trim()) throw new Error("empty completion");
        gen?.end({ output: out });
        return out;
      } catch (e) {
        abort.signal.throwIfAborted();
        logger.warn("agent llm step: groq failed, trying gemini", { step: name, err: e });
        const out = await generateGemini(prompt, opts); // throws → graph node fails open
        gen?.end({ output: out, model: GEMINI_TEXT_MODEL });
        return out;
      }
    },
  };

  const started = Date.now();
  const encoder = new TextEncoder();
  const finish = deferCompletion();
  let provider: string | undefined;
  let rounds = 0;
  const complete = (outcome: "completed" | "aborted" | "error") =>
    finish({
      outcome,
      provider,
      rounds,
      llmCalls,
      mode: wantAnswer ? "stream" : "context-only",
      ...(failedSearches > 0 && { failedSearches }),
      ...(droppedCitations > 0 && { droppedCitations }),
    });

  const onDisconnect = () => {
    abort.abort();
    complete("aborted");
  };
  // req.signal covers a client that left before the response was ever read or cancelled.
  if (req.signal.aborted) onDisconnect();
  else req.signal.addEventListener("abort", onDisconnect, { once: true });

  const body = new ReadableStream<Uint8Array>({
    async start(controller) {
      const send = (e: AgentEvent) => {
        if (!abort.signal.aborted) controller.enqueue(encoder.encode(encodeEvent(e)));
      };
      let outcome: "completed" | "error" = "completed";
      try {
        // Run the graph, forwarding each node's step as it completes.
        const graph = buildAgentGraph(deps);
        let final: AgentStateType | null = null;
        let sentSteps = 0;
        for await (const state of await graph.stream({ question }, { streamMode: "values" })) {
          final = state as AgentStateType;
          for (const step of final.steps.slice(sentSteps)) {
            send({ type: "step", step });
            trace?.event({ name: `step:${step.node}`, output: step });
          }
          sentSteps = final.steps.length;
          rounds = final.round ?? 0;
          if (abort.signal.aborted) return;
        }
        if (!final) throw new Error("agent produced no state");

        // Same chunk budget as one-shot RAG (topK), so A/B evals compare selection, not volume.
        const context = fitContext(selectContext(final.chunks, final.relevantIds, topK));
        send({ type: "context", results: context });

        if (!wantAnswer) {
          const ms = Date.now() - started;
          trace?.update({ output: { rounds: final.round, llmCalls, ms, contextIds: context.map((c) => c.id) } });
          send({ type: "done", model: "none", rounds: final.round, llmCalls, ms });
          return;
        }

        if (!hasText(context)) {
          const text = failedSearches > 0 ? FIXED_ANSWERS.searchFailed : FIXED_ANSWERS.nothingFound;
          const ms = Date.now() - started;
          provider = "none";
          trace?.update({ output: { text, rounds: final.round, llmCalls, ms, contextIds: [] } });
          send({ type: "delta", text });
          send({ type: "done", model: "none", rounds: final.round, llmCalls, ms });
          return;
        }

        const sources = numberSources(context);
        const prompt = buildAnswerPrompt(question, sources, history);
        const answerOpts = { temperature: 0.3, maxOutputTokens: 3000, signal: abort.signal };
        const answer = await streamAnswer(prompt, answerOpts, groqModel, sources.map((s) => s.n), {
          delta: (t) => send({ type: "delta", text: t }),
          // Known as soon as a provider answers, so an abort mid-answer can still name it.
          provider: (m) => (provider = providerOf(m)),
        });
        const { model, text, truncated } = answer;
        droppedCitations = answer.droppedCitations;
        if (truncated || model === "fallback") outcome = "error";
        llmCalls++;
        trace?.generation({ name: "answer", input: prompt, model, output: text, endTime: new Date() });

        const ms = Date.now() - started;
        trace?.update({ output: { text, rounds: final.round, llmCalls, ms, contextIds: context.map((c) => c.id) } });
        // A cut-off answer must not look finished: `error` replaces `done` as the last line.
        if (truncated) send({ type: "error", message: "The answer was cut off before it finished" });
        else send({ type: "done", model, rounds: final.round, llmCalls, ms });
      } catch (e) {
        outcome = "error";
        void reportError("agent request failed", e);
        trace?.update({ output: { error: e instanceof Error ? e.name : "unknown" } }); // the message can quote content
        send({ type: "error", message: "Agent request failed" });
      } finally {
        await flushTraces();
        if (!abort.signal.aborted) {
          complete(outcome);
          controller.close();
        }
      }
    },
    cancel: onDisconnect,
  });

  return new Response(body, {
    headers: {
      "Content-Type": "application/x-ndjson; charset=utf-8",
      "Cache-Control": "no-store",
      "X-Accel-Buffering": "no",
    },
  });
}

/**
 * Same provider order as /api/chat: groq stream → gemini stream → groq text → gemini text →
 * fixed fallback. A stream that fails *after* emitting text keeps what it sent (no restart,
 * which would duplicate text on the client) and is reported as `truncated`. `text` is what the client
 * was sent, after the citation and metadata checks.
 */
async function streamAnswer(
  prompt: LlmPrompt,
  opts: { temperature: number; maxOutputTokens: number; signal: AbortSignal },
  groqModel: string,
  allowedSources: number[],
  on: { delta: (t: string) => void; provider: (model: string) => void }
): Promise<{ model: string; text: string; truncated?: boolean; droppedCitations: number }> {
  const { signal } = opts;
  const streams: [string, () => Promise<ReadableStream<Uint8Array>>][] = [
    [groqModel, () => openGroqChatTextStream(prompt, opts)],
    [GEMINI_TEXT_MODEL, () => openGeminiChatTextStream(prompt, opts)],
  ];
  for (const [model, open] of streams) {
    let text = "";
    const filter = createAnswerFilter(allowedSources);
    const emit = (t: string) => {
      if (!t) return;
      text += t;
      on.delta(t);
    };
    const result = () => ({ model, text, droppedCitations: filter.droppedCitations });
    if (signal.aborted) return result();
    try {
      const reader = (await open()).getReader();
      on.provider(model);
      const stop = () => void reader.cancel().catch(() => {});
      if (signal.aborted) stop();
      else signal.addEventListener("abort", stop, { once: true });
      const dec = new TextDecoder();
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        emit(filter.push(dec.decode(value, { stream: true })));
      }
      if (!signal.aborted) emit(filter.push(dec.decode()) + filter.end());
      if (text || signal.aborted) return result();
    } catch (e) {
      if (signal.aborted) return result();
      if (text) {
        const failure = markProviderError(e, { provider: providerOf(model), model });
        void reportError("agent answer stream failed mid-response", failure);
        return { ...result(), truncated: true };
      }
      logger.warn("agent answer stream failed", { model, err: e });
    }
  }
  const texts: [string, () => Promise<string>][] = [
    [groqModel, () => generateGroq(prompt, opts)],
    [GEMINI_TEXT_MODEL, () => generateGemini(prompt, opts)],
  ];
  for (const [model, gen] of texts) {
    if (signal.aborted) return { model, text: "", droppedCitations: 0 };
    try {
      const filter = createAnswerFilter(allowedSources);
      const text = (filter.push((await gen()).trim()) + filter.end()).trim();
      if (text) {
        on.provider(model);
        on.delta(text);
        return { model, text, droppedCitations: filter.droppedCitations };
      }
    } catch (e) {
      if (signal.aborted) return { model, text: "", droppedCitations: 0 };
      logger.warn("agent answer generateText failed", { model, err: e });
    }
  }
  void reportError("agent: all providers failed", new Error("all providers failed"));
  on.provider("fallback");
  on.delta(FIXED_ANSWERS.unavailable);
  return { model: "fallback", text: FIXED_ANSWERS.unavailable, droppedCitations: 0 };
}

export const POST = withRoute("/api/agent", agent);
