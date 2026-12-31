import MoreDocuments from "@/components/MoreDocuments";
import { S } from "@/components/styles";
import { chunkScore, DEGRADED_SEARCH, fileTypeIcon, ScoreBar, scoreTone, SearchModeBadge, ViewTitle, WarnNotice } from "@/components/ui";
import DocumentChunks from "@/components/views/DocumentChunks";
import type { ChunkInspectorState } from "@/hooks/useChunkInspector";
import type { DocumentsState } from "@/hooks/useDocuments";
import { plural } from "@/lib/client/plural";

export default function ChunksView({
  docs,
  inspector,
  useHybridSearch,
}: {
  docs: DocumentsState;
  inspector: ChunkInspectorState;
  useHybridSearch: boolean;
}) {
  const { documentId, setDocumentId, query, setQuery, results, degraded, searching, search, expanded, toggle, jumpTarget, clearJump } = inspector;
  const { documents } = docs;
  return (
    <div style={{ animation: "fadeUp 0.4s ease" }}>
      <div style={S.viewHead}>
        <div>
          <ViewTitle>Chunk Inspector</ViewTitle>
          <p className="text-sm text-[var(--text)] md:text-base">Explore and semantically search the vector store · <SearchModeBadge mode={useHybridSearch ? "hybrid" : "vector"} /></p>
        </div>
      </div>

      <div style={{ ...S.card, marginBottom: 16 }}>
        <h3 style={S.cardTitle}>🔍 {useHybridSearch ? "Hybrid" : "Semantic"} Search</h3>
        <div className="mb-2.5 flex flex-col gap-2 sm:flex-row sm:flex-wrap sm:items-center">
          <select
            value={documentId || ""}
            onChange={(e) => setDocumentId(e.target.value || null)}
            style={S.selectInput}
          >
            <option value="">All Documents</option>
            {documents.map((d) => (
              <option key={d.id} value={d.id}>{d.name}</option>
            ))}
          </select>
          <input
            type="text"
            placeholder="Search chunks…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => e.key === "Enter" && search()}
            style={{ ...S.input, flex: 1 }}
          />
          <button
            onClick={search}
            disabled={searching || !query.trim()}
            className="hov"
            style={{ ...S.btnPri, opacity: searching || !query.trim() ? 0.4 : 1 }}
          >
            {searching ? "…" : "Search"}
          </button>
        </div>

        {results && (
          <div>
            {degraded && <WarnNotice>{DEGRADED_SEARCH}</WarnNotice>}
            <p style={{ fontSize: 12, color: "var(--text)", marginBottom: 10 }}>
              {plural(results.length, "chunk")} found
              {useHybridSearch && " · scores: match score from vector distance, and kw = full-text rank"}
            </p>
            {results.map((c, i) => (
              <div key={c.id} style={{
                padding: "10px 12px", marginBottom: 6,
                background: "var(--surface2)", borderRadius: 6,
                borderLeft: `3px solid ${scoreTone(chunkScore(c, useHybridSearch)).color}`,
              }}>
                <div style={{ display: "flex", justifyContent: "space-between", gap: 8, marginBottom: 6 }}>
                  <span style={{ fontSize: 11, fontWeight: 600, color: "var(--accent2)", minWidth: 0, overflowWrap: "anywhere" }}>
                    {c.documentName} · Chunk #{c.chunkIndex}
                  </span>
                  <span style={{ display: "flex", alignItems: "center", gap: 8, flexShrink: 0 }}>
                    {useHybridSearch && (
                      <span className="mono" style={{ fontSize: 12, color: "var(--muted)" }} title="Keyword (full-text) score">
                        kw {c.bm25Score?.toFixed(2) ?? "—"}
                      </span>
                    )}
                    <span className={`chip ${scoreTone(chunkScore(c, useHybridSearch)).chip}`}>{scoreTone(chunkScore(c, useHybridSearch)).label}</span>
                  </span>
                </div>
                <ScoreBar score={chunkScore(c, useHybridSearch)} />
                <div style={{ marginTop: 6, fontSize: 12, color: "var(--text-bright)", lineHeight: 1.6, fontFamily: "var(--font-mono), ui-monospace, monospace", overflowWrap: "anywhere" }}>{c.content}</div>
                <div style={{ marginTop: 4, fontSize: 12, color: "var(--text)" }}>
                  {plural(c.content.length, "char")}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      <div style={S.card}>
        <h3 style={S.cardTitle}>📦 All Chunks by Document</h3>
        {documents.map((doc) => (
          <details
            key={doc.id}
            open={expanded[doc.id] ?? false}
            onToggle={(e) => toggle(doc.id, e.currentTarget.open)}
            style={{ marginBottom: 8 }}
          >
            <summary style={{ cursor: "pointer", padding: "8px 10px", background: "var(--surface2)", borderRadius: 4, fontSize: 12, fontWeight: 600, color: "var(--text-bright)", display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
              <span style={{ minWidth: 0, overflowWrap: "anywhere" }}>{fileTypeIcon(doc.fileType)} {doc.name}</span>
              <span style={{ fontSize: 12, color: "var(--text)", fontFamily: "var(--font-mono), ui-monospace, monospace", flexShrink: 0 }}>{plural((doc.status === "indexed" ? doc.chunks : doc.chunksDone) ?? 0, "chunk")}</span>
            </summary>
            {expanded[doc.id] && (
              <DocumentChunks doc={doc} jumpToId={jumpTarget?.docId === doc.id ? jumpTarget.chunkId : null} onJumped={clearJump} />
            )}
          </details>
        ))}
        <MoreDocuments docs={docs} auto />
      </div>
    </div>
  );
}
