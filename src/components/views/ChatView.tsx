import { useRef } from "react";
import { S } from "@/components/styles";
import { DEGRADED_SEARCH, LLM_BUDGET_SPENT, SearchModeBadge, ViewTitle, WarnNotice } from "@/components/ui";
import ChatMessageItem from "@/components/views/ChatMessageItem";
import SourcesDrawer from "@/components/views/SourcesDrawer";
import type { ChatState } from "@/hooks/useChat";
import type { DocumentsState } from "@/hooks/useDocuments";
import { plural } from "@/lib/client/plural";
import type { RetrievalResult } from "@/lib/retrievalResult";

export default function ChatView({
  chat,
  docs,
  useHybridSearch,
  onOpenChunk,
}: {
  chat: ChatState;
  docs: DocumentsState;
  useHybridSearch: boolean;
  onOpenChunk: (chunk: RetrievalResult) => void;
}) {
  const {
    messages, clearMessages, input, setInput, loading, submit, stop, suggest,
    sources, degraded, llmBudgetSpent, sourcesOpen, setSourcesOpen, showSources, endRef, inputRef,
  } = chat;
  const sourcesBtnRef = useRef<HTMLButtonElement | null>(null);

  return (
    <div
      className="flex min-h-0 flex-1 flex-col"
      style={{ animation: "fadeUp 0.4s ease" }}
    >
      <div className="mb-3.5 flex flex-col gap-3 border-b border-[var(--border)] pb-3 sm:flex-row sm:items-start sm:justify-between">
        <div className="min-w-0">
          <ViewTitle>Knowledge Q&A</ViewTitle>
          <div className="flex flex-wrap items-center gap-2" style={{ marginTop: 2 }}>
            <p className="text-sm text-[var(--text)] md:text-base">{plural(docs.totalDocuments, "doc")} · {plural(docs.totalChunks, "chunk")}</p>
            <SearchModeBadge mode={useHybridSearch ? "hybrid" : "vector"} />
            <span style={{ fontSize: 12, color: "var(--accent)", fontFamily: "var(--font-mono), ui-monospace, monospace" }}>⟳ Streaming</span>
          </div>
        </div>
        <div className="flex shrink-0 flex-wrap gap-2">
          <button
            ref={sourcesBtnRef}
            onClick={() => setSourcesOpen((v) => !v)}
            className="hov"
            style={{ ...S.btnOut, padding: "5px 12px", fontSize: 11, borderColor: sourcesOpen ? "var(--primary)" : "var(--border)" }}
          >
            Sources
          </button>
          <button onClick={clearMessages} className="hov" style={{ ...S.btnOut, padding: "5px 12px", fontSize: 11 }}>Clear</button>
        </div>
      </div>

      <div className="flex min-h-0 flex-1 flex-col gap-4 lg:flex-row lg:gap-3.5">
        {/* Chat Column */}
        <div className="flex min-h-0 min-w-0 flex-1 flex-col">
          <div className="flex min-h-0 flex-1 flex-col gap-3 overflow-y-auto pb-2.5">
            {messages.length === 0 && (
              <div className="panel mx-auto w-full max-w-[720px] p-4 sm:p-5">
                <div className="flex flex-col gap-4">
                  <div className="min-w-0">
                    <div className="kicker">Start a session</div>
                    <div className="mt-1 text-sm font-semibold text-[var(--text-bright)]">
                      Ask a question about your indexed documents
                    </div>
                    <div className="mt-1 text-xs text-[var(--muted)]">
                      Tip: click any <span className="mono">[Source N]</span> pill to open the sources drawer.
                    </div>
                  </div>
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                    {[
                      "Summarize the main themes across the documents.",
                      "What are the key risks mentioned? Cite sources.",
                      "List important numbers and where they appear.",
                    ].map((q) => (
                      <button
                        key={q}
                        type="button"
                        className="hov mono"
                        onClick={() => suggest(q)}
                        style={{
                          padding: "10px 12px",
                          borderRadius: 12,
                          border: "1px solid var(--border)",
                          background: "var(--surface)",
                          color: "var(--text-bright)",
                          fontSize: 12,
                          lineHeight: 1.45,
                          textAlign: "left",
                        }}
                      >
                        {q}
                      </button>
                    ))}
                  </div>
                </div>
              </div>
            )}

            {messages.map((msg, i) => (
              <ChatMessageItem key={i} msg={msg} onShowSources={showSources} onFollowUp={suggest} />
            ))}

            {loading &&
              !messages.some((m) => m.role === "assistant" && m.streaming) && (
              <div style={{ display: "flex", justifyContent: "flex-start" }}>
                <div style={{ padding: "12px 16px", borderRadius: 10, background: "var(--surface2)", border: "1px solid var(--border)" }}>
                  <div style={{ display: "flex", gap: 4, alignItems: "center" }}>
                    {[0, 1, 2].map((i) => (
                      <div key={i} style={{ width: 5, height: 5, borderRadius: "50%", background: "var(--primary)", animation: `pulse 1s ease ${i * 0.15}s infinite` }} />
                    ))}
                    <span style={{ fontSize: 11, color: "var(--text)", fontFamily: "var(--font-mono), ui-monospace, monospace", marginLeft: 6 }}>
                      Embedding → {useHybridSearch ? "Full-text + vector" : "Vector"} search → Streaming…
                    </span>
                  </div>
                </div>
              </div>
            )}
            <div ref={endRef} />
          </div>

          {degraded && (
            <div style={{ paddingBottom: 10 }}>
              <WarnNotice>{DEGRADED_SEARCH}</WarnNotice>
            </div>
          )}
          {llmBudgetSpent && (
            <div style={{ paddingBottom: 10 }}>
              <WarnNotice>{LLM_BUDGET_SPENT}</WarnNotice>
            </div>
          )}
          <div style={{ display: "flex", gap: 8, padding: "12px 0", borderTop: "1px solid var(--border)" }}>
            <input
              ref={inputRef}
              type="text"
              placeholder="Ask about your documents…"
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && submit()}
              disabled={loading}
              style={{ ...S.input, flex: 1, padding: "11px 14px", fontSize: 13 }}
            />
            {loading ? (
              <button
                key="stop"
                type="button"
                // It takes the place of Send: the second click of a double-click must not stop the answer.
                onClick={(e) => e.detail < 2 && stop()}
                className="hov"
                style={{ ...S.btnOut, whiteSpace: "nowrap" }}
              >
                ■ Stop
              </button>
            ) : (
              <button
                key="send"
                onClick={submit}
                disabled={!input.trim()}
                className="hov"
                style={{ ...S.btnPri, opacity: input.trim() ? 1 : 0.4 }}
              >
                Send →
              </button>
            )}
          </div>
        </div>

        {/* Sources Drawer */}
        {sourcesOpen && (
          <SourcesDrawer
            sources={sources}
            useHybridSearch={useHybridSearch}
            openerRef={sourcesBtnRef}
            onClose={() => setSourcesOpen(false)}
            onOpenChunk={onOpenChunk}
          />
        )}
      </div>
    </div>
  );
}
