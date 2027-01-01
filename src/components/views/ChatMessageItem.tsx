import { Component, type ReactNode } from "react";
import Markdown from "@/components/Markdown";
import { AgentTrace, ConfBadge, SearchModeBadge, WarnNotice } from "@/components/ui";
import type { ChatMessage } from "@/lib/client/types";
import type { RetrievalResult } from "@/lib/retrievalResult";

type Props = {
  msg: ChatMessage;
  onShowSources: (chunks: RetrievalResult[]) => void;
  onFollowUp: (question: string) => void;
};

/** Contains a message that fails to render, so one bad answer can't take the conversation down with it. */
export class MessageBoundary extends Component<{ msg: ChatMessage; children: ReactNode }, { failed: boolean }> {
  state = { failed: false };

  static getDerivedStateFromError() {
    return { failed: true };
  }

  componentDidUpdate(prev: { msg: ChatMessage }) {
    // A new message (or the finished version of a streaming one) in this slot gets a fresh try.
    if (this.state.failed && prev.msg !== this.props.msg) this.setState({ failed: false });
  }

  render() {
    return this.state.failed ? <WarnNotice>This message could not be displayed.</WarnNotice> : this.props.children;
  }
}

export default function ChatMessageItem(props: Props) {
  return (
    <MessageBoundary msg={props.msg}>
      <MessageBody {...props} />
    </MessageBoundary>
  );
}

function MessageBody({ msg, onShowSources, onFollowUp }: Props) {
  return (
    <div style={{
      display: "flex",
      justifyContent: msg.role === "user" ? "flex-end" : "flex-start",
      animation: "fadeUp 0.3s ease",
    }}>
      {msg.role === "user" ? (
        <div
          style={{
            maxWidth: "min(88%, 560px)",
            padding: "11px 14px",
            borderRadius: "16px 16px 4px 16px",
            background:
              "var(--btn-bg)",
            color: "var(--btn-fg)",
            boxShadow: "var(--shadow)",
          }}
        >
          <p dir="auto" style={{ fontSize: 13, lineHeight: 1.55, fontWeight: 550, overflowWrap: "anywhere", textAlign: "start" }}>{msg.text}</p>
          <p className="mono" style={{ fontSize: 11, opacity: 0.7, marginTop: 6, textAlign: "right" }}>
            {msg.timestamp}
          </p>
        </div>
      ) : msg.streaming ? (
        /* ─── Streaming message ─── */
        <div style={{ maxWidth: "min(94%, 680px)", padding: "12px 16px", borderRadius: "16px 16px 16px 4px", background: "var(--panel)", border: "1px solid var(--border)" }}>
          {msg.agentSteps && <AgentTrace steps={msg.agentSteps} live />}
          <div className="mono" style={{ fontSize: 12, color: "var(--primary-text)", marginBottom: 8, display: "flex", alignItems: "center", gap: 8 }}>
            <span style={{ animation: "pulse 1s infinite" }}>⟳</span>{" "}
            {msg.agentSteps && !msg.streamText ? "Agent working…" : "Generating…"}
          </div>
          <Markdown text={msg.streamText} streaming tail={<span className="streaming-cursor" />} />
        </div>
      ) : (
        /* ─── Final assistant message ─── */
        <div style={{ maxWidth: "min(94%, 680px)", padding: "14px 16px", borderRadius: "16px 16px 16px 4px", background: "var(--panel)", border: "1px solid var(--border)" }}>
          <div style={{ display: "flex", gap: 6, alignItems: "center", marginBottom: 8, flexWrap: "wrap" }}>
            {!msg.stopped && <ConfBadge level={msg.confidence} />}
            <SearchModeBadge mode={msg.searchMode} />
            {msg.agentSteps && <span className="chip chip-info mono" style={{ fontSize: 11 }}>Agent</span>}
            <span className="mono" style={{ fontSize: 12, color: "var(--muted)" }}>{msg.timestamp}</span>
          </div>
          {msg.agentSteps && msg.agentSteps.length > 0 && <AgentTrace steps={msg.agentSteps} live={false} />}
          <div style={{ marginBottom: 10 }}>
            <Markdown
              text={msg.text}
              onCitationClick={(i) => {
                if (msg.retrievedChunks[i]) onShowSources(msg.retrievedChunks);
              }}
            />
          </div>
          {msg.stopped && (
            <p style={{ fontSize: 12, color: "var(--muted)", marginBottom: 10 }}>
              {msg.text ? "You stopped this answer, so it is incomplete." : "You stopped this answer before it began."}
            </p>
          )}
          {msg.interrupted && (
            <div style={{ marginBottom: 10 }}>
              <WarnNotice>The answer was interrupted and may be incomplete.</WarnNotice>
            </div>
          )}
          {msg.retrievedChunks.length > 0 && (
            <div style={{ marginBottom: 10, display: "flex", gap: 8, flexWrap: "wrap" }}>
              <button
                type="button"
                onClick={() => onShowSources(msg.retrievedChunks)}
                className="hov mono"
                style={{
                  padding: "6px 10px",
                  borderRadius: 999,
                  border: "1px solid var(--border)",
                  background: "var(--panel)",
                  color: "var(--text-bright)",
                  fontSize: 11,
                }}
              >
                Open sources ({msg.retrievedChunks.length})
              </button>
            </div>
          )}
          {msg.keyEntities?.length > 0 && (
            <div style={{ display: "flex", gap: 4, flexWrap: "wrap", marginBottom: 8 }}>
              {msg.keyEntities.map((e, ei) => (
                <span key={ei} dir="auto" style={{ minWidth: 0, overflowWrap: "anywhere", fontSize: 12, padding: "2px 7px", borderRadius: 4, background: "color-mix(in srgb, var(--accent) 8%, transparent)", color: "var(--accent)", fontFamily: "var(--font-mono), ui-monospace, monospace" }}>{e}</span>
              ))}
            </div>
          )}
          {msg.followUps?.length > 0 && (
            <div style={{ marginTop: 8, paddingTop: 8, borderTop: "1px solid var(--border)" }}>
              <p style={{ fontSize: 12, color: "var(--text)", marginBottom: 4, fontFamily: "var(--font-mono), ui-monospace, monospace", textTransform: "uppercase" }}>Follow-ups</p>
              {msg.followUps.map((q, qi) => (
                <button
                  key={qi}
                  dir="auto"
                  onClick={() => onFollowUp(q)}
                  className="hov"
                  style={{ display: "block", width: "100%", textAlign: "start", overflowWrap: "anywhere", padding: "4px 8px", marginBottom: 3, background: "transparent", border: "1px solid var(--border)", borderRadius: 4, color: "var(--primary)", fontSize: 11, cursor: "pointer", fontFamily: "var(--font-sans), sans-serif" }}
                >
                  → {q}
                </button>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  );
}
