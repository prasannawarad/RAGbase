import type { KeyboardEvent } from "react";
import type { SearchMode } from "@/lib/client/types";

/** One place for the match-quality thresholds, so chips, borders and bars never disagree. */
export function scoreTone(v: number): { chip: string; label: string; color: string } {
  if (v >= 0.6) return { chip: "chip-ok", label: "Strong", color: "var(--accent)" };
  if (v >= 0.4) return { chip: "chip-warn", label: "Fair", color: "var(--warn)" };
  return { chip: "chip-danger", label: "Weak", color: "var(--danger)" };
}

/** The score the UI shows for a result: 1 / (1 + vector distance), also in hybrid mode (the fused RRF score isn't a percentage). */
export const chunkScore = (c: { vectorScore?: number; score?: number }, useHybrid: boolean) =>
  (useHybrid ? c.vectorScore : c.score) ?? 0;

/** Keyboard activation (Enter/Space) for non-button elements that act like buttons, radios or checkboxes. */
export function onActivate(action: () => void) {
  return (e: KeyboardEvent) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      action();
    }
  };
}

export function fileTypeIcon(type: string | undefined) {
  if (type === "pdf") return "📕";
  if (type === "md") return "📝";
  if (type === "csv") return "📊";
  return "📄";
}

/** Small amber notice for results the user should not take at face value. */
export function WarnNotice({ children }: { children: string }) {
  return (
    <div role="status">
      <span className="chip chip-warn">⚠ {children}</span>
    </div>
  );
}

export const DEGRADED_SEARCH = "Search results are unreliable: embeddings are temporarily unavailable.";
export const LLM_BUDGET_SPENT = "Daily AI limit reached: showing plain search results, without rewrite or rerank.";

export function ViewTitle({ children }: { children: string }) {
  return (
    <h2 className="font-display text-2xl font-semibold tracking-tight text-[var(--text-bright)] md:text-3xl" style={{ marginBottom: 3 }}>
      {children}
    </h2>
  );
}

/** One label/value line in the pipeline info cards. */
export function InfoRow({ label, value, color }: { label: string; value: string; color: string }) {
  return (
    <div style={{ display: "flex", justifyContent: "space-between", padding: "5px 0", borderBottom: "1px solid var(--border)", fontSize: 12 }}>
      <span style={{ color: "var(--text)" }}>{label}</span>
      <span style={{ color, fontFamily: "var(--font-mono), ui-monospace, monospace", fontWeight: 600 }}>{value}</span>
    </div>
  );
}

export function ConfBadge({ level }: { level: string }) {
  const tone = level === "high" ? "chip-ok" : level === "medium" ? "chip-warn" : "chip-danger";
  return (
    <span className={`chip ${tone}`} style={{ textTransform: "uppercase", letterSpacing: "0.05em", fontWeight: 800, fontFamily: "var(--font-mono), ui-monospace, monospace" }}>
      {level}
    </span>
  );
}

export function SearchModeBadge({ mode }: { mode: SearchMode }) {
  return (
    <span style={{
      fontSize: 11, fontWeight: 700, padding: "1px 6px", borderRadius: 4,
      background: mode === "hybrid" ? "color-mix(in srgb, var(--accent2) 9%, transparent)" : "color-mix(in srgb, var(--primary) 9%, transparent)",
      color: mode === "hybrid" ? "var(--accent2)" : "var(--primary)",
      fontFamily: "var(--font-mono), ui-monospace, monospace", textTransform: "uppercase", whiteSpace: "nowrap",
    }}>{mode === "hybrid" ? "⚡ Hybrid" : "◈ Vector"}</span>
  );
}

/** Agent-mode step list: live (all steps shown) while streaming, collapsible afterwards. */
export function AgentTrace({ steps, live }: { steps: string[]; live: boolean }) {
  const list = (
    <ol style={{ listStyle: "none", padding: 0, margin: 0, display: "grid", gap: 3 }}>
      {steps.map((s, i) => (
        <li key={i} className="mono" style={{ fontSize: 11, color: "var(--text)", lineHeight: 1.5, display: "flex", gap: 6, minWidth: 0 }}>
          <span style={{ color: "var(--accent)", flexShrink: 0 }}>✓</span>
          <span style={{ overflowWrap: "anywhere" }}>{s}</span>
        </li>
      ))}
    </ol>
  );
  if (live) return <div style={{ marginBottom: 8 }}>{list}</div>;
  return (
    <details style={{ marginBottom: 10 }}>
      <summary className="mono" style={{ fontSize: 11, color: "var(--muted)", cursor: "pointer", marginBottom: 4 }}>
        Agent trace ({steps.length} step{steps.length === 1 ? "" : "s"})
      </summary>
      {list}
    </details>
  );
}

export function ScoreBar({ score, max = 1 }: { score: number; max?: number }) {
  return (
    <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
      <div style={{ flex: 1, height: 4, background: "var(--surface3)", borderRadius: 2, overflow: "hidden" }}>
        <div style={{
          width: `${(score / max) * 100}%`, height: "100%", borderRadius: 2,
          background: scoreTone(score).color,
          transition: "width 0.6s ease",
        }} />
      </div>
      <span style={{
        fontSize: 12, fontWeight: 700, color: "var(--text-bright)",
        fontFamily: "var(--font-mono), ui-monospace, monospace", minWidth: 40,
      }}>{(score * 100).toFixed(1)}%</span>
    </div>
  );
}

/** Answer text with every [Source N] turned into a button (disabled without a handler, while streaming). */
export function CitedText({ text, onCitationClick }: { text: string; onCitationClick?: (sourceIndex: number) => void }) {
  const parts = text.split(/(\[Source\s+\d+\])/g);
  return parts.map((p, idx) => {
    const m = p.match(/^\[Source\s+(\d+)\]$/);
    if (!m) return <span key={idx}>{p}</span>;
    const n = Number(m[1]);
    if (!Number.isFinite(n) || n <= 0) return <span key={idx}>{p}</span>;
    return (
      <button
        key={idx}
        type="button"
        disabled={!onCitationClick}
        onClick={() => onCitationClick?.(n - 1)}
        className="hov mono"
        style={{
          display: "inline-flex",
          alignItems: "center",
          gap: 6,
          padding: "2px 8px",
          margin: "0 2px",
          borderRadius: 999,
          border: "1px solid var(--border)",
          background: "var(--primary-soft)",
          color: "var(--text-bright)",
          fontSize: 11,
          lineHeight: 1.4,
          cursor: onCitationClick ? "pointer" : "default",
          verticalAlign: "baseline",
          whiteSpace: "nowrap",
        }}
      >
        {p}
      </button>
    );
  });
}
