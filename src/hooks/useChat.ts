import { useEffect, useRef, useState } from "react";
import { consumeAgentResponse, consumeRagChatResponse, parseStreamedResponse, stoppedMessage } from "@/lib/client/chat";
import { errorToMessage } from "@/lib/client/http";
import { recentTurns } from "@/lib/client/prompts";
import { fetchRetrieve } from "@/lib/client/retrieve";
import type { ChatMessage, FinalMessage, QueryLogEntry, StreamingMessage } from "@/lib/client/types";
import type { RetrievalResult } from "@/lib/retrievalResult";
import type { RetrievalSettings } from "@/hooks/useRetrievalSettings";

/** Conversation state and the ask → retrieve → stream flow (one-shot RAG or agent mode). */
export function useChat({
  settings,
  visible,
  onError,
}: {
  settings: RetrievalSettings;
  /** Whether the chat view is on screen (controls input focus). */
  visible: boolean;
  onError: (msg: string) => void;
}) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);
  const [sources, setSources] = useState<RetrievalResult[]>([]);
  const [degraded, setDegraded] = useState(false); // the latest retrieval used mock embeddings
  const [llmBudgetSpent, setLlmBudgetSpent] = useState(false); // the latest retrieval skipped rewrite and rerank
  const [sourcesOpen, setSourcesOpen] = useState(false);
  const [queryLog, setQueryLog] = useState<QueryLogEntry[]>([]);
  // Refs live here, not in ChatView: these effects must not re-run just because the view was re-opened.
  const endRef = useRef<HTMLDivElement | null>(null);
  const inputRef = useRef<HTMLInputElement | null>(null);
  /** Cancels the answer being generated. The server sees the disconnect and stops spending LLM quota. */
  const inFlight = useRef<AbortController | null>(null);
  useEffect(() => () => inFlight.current?.abort(), []);

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  useEffect(() => {
    if (!loading && visible) inputRef.current?.focus();
  }, [loading, visible]);

  /** Bumped by Clear: a question still being answered must not write into the new conversation. */
  const conversation = useRef(0);

  const submit = async () => {
    if (!input.trim() || loading) return;
    const started = conversation.current;
    const cleared = () => conversation.current !== started;
    const question = input.trim();
    const { topK, similarityThreshold, useHybridSearch, useRerank, useRewrite, useAgent } = settings;
    const searchMode = useHybridSearch ? "hybrid" : "vector";
    const history = recentTurns(messages);
    const streamId = `stream_${Date.now()}`;

    const startStream = (agentSteps?: string[]) =>
      setMessages((prev) => [
        ...prev,
        {
          id: streamId,
          role: "assistant",
          streaming: true,
          streamText: "",
          searchMode,
          timestamp: new Date().toLocaleTimeString(),
          ...(agentSteps ? { agentSteps } : {}),
        },
      ]);
    const patchStream = (changes: Partial<Pick<StreamingMessage, "streamText" | "agentSteps">>) =>
      setMessages((prev) =>
        prev.map((m) => (m.role === "assistant" && m.streaming && m.id === streamId ? { ...m, ...changes } : m))
      );

    const request = (inFlight.current = new AbortController());
    setInput("");
    setLoading(true);
    onError("");
    setMessages((prev) => [...prev, { role: "user", text: question, timestamp: new Date().toLocaleTimeString() }]);

    // Outside the try: Stop keeps what these hold.
    let results: RetrievalResult[] = [];
    let streamed = "";
    let agentSteps: string[] | undefined;
    const showDelta = (streamText: string) => {
      streamed = streamText;
      patchStream({ streamText });
    };

    try {
      let fullRaw: string;
      let interrupted: boolean;

      if (useAgent) {
        // Agent mode: the server plans, retrieves, grades and (if needed) searches again,
        // then streams the answer. Retrieval settings other than topK / hybrid don't apply.
        const steps: string[] = (agentSteps = []);
        setDegraded(false);
        setLlmBudgetSpent(false);
        startStream([]);
        const r = await consumeAgentResponse(
          {
            question,
            topK,
            useHybrid: useHybridSearch,
            history,
          },
          {
            step: (line) => {
              steps.push(line);
              patchStream({ agentSteps: [...steps] });
            },
            context: (chunks) => {
              results = chunks;
              if (!cleared()) setSources(chunks);
            },
            delta: showDelta,
          },
          request.signal
        );
        results = r.context;
        ({ raw: fullRaw, interrupted } = r);
      } else {
        const retrieved = await fetchRetrieve(
          { query: question, topK, useHybrid: useHybridSearch, rerank: useRerank, rewrite: useRewrite },
          request.signal
        );
        if (cleared()) return;
        if (retrieved.error) {
          // Asking with no sources would answer "nothing found in your documents", which is not what happened.
          startStream();
          throw new Error(retrieved.error);
        }
        setDegraded(retrieved.degraded);
        setLlmBudgetSpent(retrieved.llmBudgetSpent);
        results = retrieved.results.filter(
          (r) => ((useHybridSearch ? r.vectorScore : r.score) ?? 0) >= similarityThreshold
        );
        setSources(results);
        startStream();
        const ask = { question, chunkIds: results.map((r) => r.id), history };
        ({ raw: fullRaw, interrupted } = await consumeRagChatResponse(ask, showDelta, request.signal));
      }

      if (cleared()) return;
      const { answer, metadata } = parseStreamedResponse(fullRaw);
      const confidence = metadata.confidence || "medium";
      const finalEntry: FinalMessage = {
        id: streamId,
        role: "assistant",
        streaming: false,
        text: answer,
        confidence,
        sourcesUsed: metadata.sources_used || [],
        keyEntities: metadata.key_entities || [],
        followUps: metadata.follow_up_questions || [],
        retrievedChunks: results,
        searchMode,
        timestamp: new Date().toLocaleTimeString(),
        ...(agentSteps ? { agentSteps } : {}),
        ...(interrupted ? { interrupted } : {}),
      };
      setMessages((prev) => prev.map((m) => (m.role === "assistant" && m.id === streamId ? finalEntry : m)));
      setQueryLog((prev) => [
        ...prev,
        {
          question,
          timestamp: new Date().toLocaleString(),
          confidence,
          topScore: results[0]?.vectorScore || results[0]?.score || 0,
          sourcesUsed: metadata.sources_used?.length || 0,
          chunksSearched: results.length,
          searchMode,
        },
      ]);
    } catch (err: unknown) {
      if (request.signal.aborted) {
        if (cleared()) return;
        const timestamp = new Date().toLocaleTimeString();
        const stopped = stoppedMessage({ id: streamId, streamText: streamed, searchMode, timestamp, ...(agentSteps ? { agentSteps } : {}) }, results);
        // Stopped during the search, there is no message to replace yet.
        setMessages((prev) => [...prev.filter((m) => m.role === "user" || m.id !== streamId), stopped]);
        return;
      }
      console.error(err);
      if (cleared()) return;
      setMessages((prev) =>
        prev.map((m) =>
          m.role === "assistant" && m.streaming
            ? ({
                id: m.id,
                role: "assistant",
                streaming: false,
                text: "Error processing your question. Please try again.",
                confidence: "low",
                sourcesUsed: [],
                keyEntities: [],
                followUps: [],
                retrievedChunks: [],
                searchMode: m.searchMode,
                timestamp: m.timestamp,
                agentSteps: m.agentSteps,
              } satisfies FinalMessage)
            : m
        )
      );
      onError(errorToMessage(err));
    } finally {
      if (!cleared()) setLoading(false);
    }
  };

  /** Fill the input (suggested or follow-up question) without sending it. */
  const suggest = (question: string) => {
    setInput(question);
    inputRef.current?.focus();
  };

  const showSources = (chunks: RetrievalResult[]) => {
    setSources(chunks);
    setSourcesOpen(true);
  };

  /** Ends the answer being written and keeps its text. */
  const stop = () => inFlight.current?.abort();

  const clearMessages = () => {
    conversation.current++;
    setLoading(false);
    setMessages([]);
    setDegraded(false);
    setLlmBudgetSpent(false);
    inFlight.current?.abort();
  };

  const reset = () => {
    clearMessages();
    setSources([]);
    setQueryLog([]);
  };

  return {
    messages, clearMessages, input, setInput, loading, submit, stop, suggest,
    sources, degraded, llmBudgetSpent, sourcesOpen, setSourcesOpen, showSources, queryLog, reset, endRef, inputRef,
  };
}

export type ChatState = ReturnType<typeof useChat>;
