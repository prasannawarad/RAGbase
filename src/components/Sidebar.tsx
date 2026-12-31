import ThemeToggle from "@/components/ThemeToggle";
import { S } from "@/components/styles";
import type { DocumentsState } from "@/hooks/useDocuments";
import type { RetrievalSettings } from "@/hooks/useRetrievalSettings";
import { VIEWS, type View } from "@/lib/client/views";

export default function Sidebar({
  docs,
  settings: { useHybridSearch, setUseHybridSearch },
  queryCount,
  view,
  onNavigate,
}: {
  docs: DocumentsState;
  settings: RetrievalSettings;
  queryCount: number;
  view: View;
  onNavigate: (view: View) => void;
}) {
  return (
    <>
      <div style={S.sidebarTop}>
        <div style={S.logoRow}>
          <div style={S.logoGem}>R</div>
          <div>
            <div style={S.logoTitle}>RAGBase</div>
            <div style={S.logoSub}>Document Intelligence</div>
          </div>
        </div>
        <div style={{ marginTop: 8, display: "flex", alignItems: "center", gap: 5 }}>
          <div
            style={{
              width: 6,
              height: 6,
              borderRadius: "50%",
              background: docs.loading ? "var(--warn)" : docs.synced ? "var(--accent)" : "var(--border2)",
              flexShrink: 0,
            }}
          />
          <span style={{ fontSize: 11, color: "var(--text)", fontFamily: "var(--font-mono), ui-monospace, monospace" }}>
            {docs.loading ? "loading…" : docs.synced ? "Supabase synced" : "not persisted"}
          </span>
        </div>
        <div style={{ marginTop: 8, display: "flex", alignItems: "center", gap: 8 }}>
          <form action="/auth/signout" method="post">
            <button type="submit" className="hov" style={{ ...S.btnDanger, padding: "5px 10px", fontSize: 12 }}>
              Sign out
            </button>
          </form>
          <span className="hidden md:inline-flex">
            <ThemeToggle />
          </span>
        </div>
      </div>

      <nav aria-label="Views" style={S.sidebarNav} className="flex-1 min-h-0 overflow-y-auto transition-all duration-200">
        {[
          { id: VIEWS.UPLOAD, icon: "⬆", label: "Upload" },
          { id: VIEWS.DOCUMENTS, icon: "📚", label: "Documents", count: docs.totalDocuments },
          { id: VIEWS.CHAT, icon: "💬", label: "Chat", disabled: !docs.totalDocuments },
          { id: VIEWS.CHUNKS, icon: "🔬", label: "Chunk Inspector", disabled: !docs.totalDocuments },
          { id: VIEWS.ANALYTICS, icon: "📊", label: "Analytics", disabled: !docs.totalDocuments },
          { id: VIEWS.PIPELINE, icon: "⚙️", label: "Pipeline" },
        ].map((item) => (
          <button
            key={item.id}
            className="hov"
            onClick={() => {
              if (item.disabled) return;
              onNavigate(item.id);
            }}
            style={{
              ...S.navItem,
              background: view === item.id ? "var(--surface3)" : "transparent",
              borderLeft: view === item.id ? "2px solid var(--primary)" : "2px solid transparent",
              opacity: item.disabled ? 0.35 : 1,
              cursor: item.disabled ? "not-allowed" : "pointer",
            }}
          >
            <span style={{ fontSize: 14 }}>{item.icon}</span>
            <span style={{ flex: 1, fontSize: 13 }}>{item.label}</span>
            {(item.count ?? 0) > 0 && <span style={S.badge}>{item.count}</span>}
          </button>
        ))}
      </nav>

      <div className="mt-auto flex shrink-0 flex-col border-t border-[var(--border)] transition-all duration-200">
        <div className="grid grid-cols-3 gap-1 px-3.5 py-2.5 text-center text-xs md:text-sm">
          {[
            { label: "Docs", value: docs.totalDocuments, color: "var(--primary)" },
            { label: "Chunks", value: docs.totalChunks, color: "var(--accent)" },
            { label: "Queries", value: queryCount, color: "var(--accent2)" },
          ].map((s) => (
            <div key={s.label} style={S.statItem}>
              <span className="break-words" style={{ fontSize: 12, color: "var(--text)" }}>
                {s.label}
              </span>
              <span
                style={{
                  fontSize: 14,
                  fontWeight: 800,
                  color: s.color,
                  fontFamily: "var(--font-mono), ui-monospace, monospace",
                }}
              >
                {s.value}
              </span>
            </div>
          ))}
        </div>

        <div style={S.sidebarFoot}>
          <div style={{ marginBottom: 8, padding: "6px 10px", background: "var(--surface2)", borderRadius: 5 }}>
            <div
              style={{
                fontSize: 11,
                color: "var(--text)",
                marginBottom: 4,
                fontFamily: "var(--font-mono), ui-monospace, monospace",
                textTransform: "uppercase",
              }}
            >
              Search Mode
            </div>
            <div style={{ display: "flex", gap: 4 }}>
              {[
                { label: "Hybrid", value: true, color: "var(--accent2)" },
                { label: "Vector", value: false, color: "var(--primary)" },
              ].map((opt) => (
                <button
                  key={opt.label}
                  onClick={() => setUseHybridSearch(opt.value)}
                  style={{
                    flex: 1,
                    padding: "6px 0",
                    fontSize: 12,
                    fontWeight: 700,
                    border: "none",
                    borderRadius: 8,
                    cursor: "pointer",
                    fontFamily: "var(--font-mono), ui-monospace, monospace",
                    background: useHybridSearch === opt.value ? `color-mix(in srgb, ${opt.color} 14%, transparent)` : "transparent",
                    color: useHybridSearch === opt.value ? opt.color : "var(--text)",
                    boxShadow: useHybridSearch === opt.value ? `inset 0 0 0 1px color-mix(in srgb, ${opt.color} 35%, transparent)` : "none",
                  }}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>
    </>
  );
}
