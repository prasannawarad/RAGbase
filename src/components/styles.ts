import type { CSSProperties } from "react";

/** Inline styles shared by the RAGBase views. Colors come from the CSS variables in globals.css. */
export const S = {
  sidebarTop: { padding: "16px 14px", borderBottom: "1px solid var(--border)" },
  logoRow: { display: "flex", alignItems: "center", gap: 8 },
  logoGem: { width: 30, height: 30, borderRadius: 8, background: "var(--btn-bg)", display: "flex", alignItems: "center", justifyContent: "center", color: "var(--btn-fg)", fontWeight: 850, fontSize: 14, fontFamily: "var(--font-mono), ui-monospace, monospace" },
  logoTitle: { fontFamily: "var(--font-display), Georgia, serif", fontSize: 16, fontWeight: 600, color: "var(--text-bright)", letterSpacing: "-0.01em" },
  logoSub: { fontSize: 11, color: "var(--text)" },
  sidebarNav: { padding: "10px 6px" },
  navItem: { width: "100%", display: "flex", alignItems: "center", gap: 8, padding: "9px 10px", borderRadius: 8, background: "transparent", border: "none", fontFamily: "var(--font-sans), system-ui, sans-serif", fontWeight: 600, color: "var(--text-bright)", cursor: "pointer", marginBottom: 2, textAlign: "left" },
  badge: { fontSize: 11, fontWeight: 700, padding: "1px 6px", borderRadius: 999, background: "var(--primary-soft)", color: "var(--primary-text)", fontFamily: "var(--font-mono), ui-monospace, monospace", fontVariantNumeric: "tabular-nums" },
  statItem: { display: "flex", flexDirection: "column", alignItems: "center", gap: 2 },
  sidebarFoot: { padding: "10px 6px", borderTop: "1px solid var(--border)" },
  input: { width: "100%", padding: "9px 12px", background: "var(--surface2)", border: "1px solid var(--border)", borderRadius: 10, color: "var(--text-bright)", fontSize: 12, fontFamily: "var(--font-sans), system-ui, sans-serif" },
  selectInput: { padding: "9px 10px", background: "var(--surface2)", border: "1px solid var(--border)", borderRadius: 10, color: "var(--text-bright)", fontSize: 12, fontFamily: "var(--font-mono), ui-monospace, monospace", minWidth: 140, maxWidth: "100%", fontVariantNumeric: "tabular-nums" },
  btnPri: { padding: "9px 16px", background: "var(--btn-bg)", border: "1px solid var(--border)", borderRadius: 12, color: "var(--btn-fg)", fontSize: 12, fontWeight: 800, fontFamily: "var(--font-sans), system-ui, sans-serif", cursor: "pointer", whiteSpace: "nowrap", boxShadow: "var(--shadow)" },
  btnOut: { padding: "9px 14px", background: "var(--panel)", border: "1px solid var(--border)", borderRadius: 12, color: "var(--text-bright)", fontSize: 12, fontWeight: 650, fontFamily: "var(--font-sans), system-ui, sans-serif", cursor: "pointer" },
  btnDanger: { padding: "9px 14px", background: "var(--danger-bg)", border: "1px solid color-mix(in srgb, var(--danger) 25%, transparent)", borderRadius: 12, color: "var(--danger)", fontSize: 11, fontWeight: 750, fontFamily: "var(--font-sans), system-ui, sans-serif", cursor: "pointer" },
  // Sticky and opaque: it must be visible however far the view is scrolled.
  errorBar: { position: "sticky", top: 8, zIndex: 10, display: "flex", alignItems: "center", gap: 8, background: "color-mix(in srgb, var(--danger) 6%, var(--surface))", border: "1px solid color-mix(in srgb, var(--danger) 20%, transparent)", borderRadius: 6, padding: "8px 14px", marginBottom: 12, fontSize: 12, color: "var(--danger)" },
  card: { background: "var(--surface)", border: "1px solid var(--border)", borderRadius: 16, padding: "16px 18px", marginBottom: 10, boxShadow: "var(--shadow)" },
  cardTitle: { fontSize: 11, fontWeight: 750, color: "var(--primary-text)", textTransform: "uppercase", letterSpacing: "0.08em", fontFamily: "var(--font-mono), ui-monospace, monospace", marginBottom: 12 },
  viewHead: { display: "flex", justifyContent: "space-between", alignItems: "flex-start", marginBottom: 16, flexWrap: "wrap", gap: 10 },
  progressTrack: { height: 4, background: "var(--surface3)", borderRadius: 2, overflow: "hidden", width: "100%" },
  progressFill: { height: "100%", borderRadius: 2, background: "linear-gradient(90deg, var(--primary), var(--accent))", transition: "width 0.5s ease", animation: "progressPulse 1.5s ease infinite" },
  cfgLabel: { display: "block", fontSize: 12, fontWeight: 700, color: "var(--text)", textTransform: "uppercase", letterSpacing: "0.08em", fontFamily: "var(--font-mono), ui-monospace, monospace", marginBottom: 4 },
  cfgVal: { textAlign: "right", fontSize: 13, fontWeight: 850, color: "var(--primary-text)", fontFamily: "var(--font-mono), ui-monospace, monospace", marginTop: 2, fontVariantNumeric: "tabular-nums" },
} satisfies Record<string, CSSProperties>;
