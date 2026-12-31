import DocumentsLoadError from "@/components/DocumentsLoadError";
import { S } from "@/components/styles";
import { InfoRow, onActivate, ViewTitle } from "@/components/ui";
import type { DocumentsState } from "@/hooks/useDocuments";
import type { RetrievalSettings } from "@/hooks/useRetrievalSettings";

export default function PipelineView({
  docs,
  settings,
  onClearAll,
}: {
  docs: DocumentsState;
  settings: RetrievalSettings;
  onClearAll: () => void;
}) {
  const {
    chunkSize, setChunkSize, chunkOverlap, setChunkOverlap, topK, setTopK,
    similarityThreshold, setSimilarityThreshold, useHybridSearch, setUseHybridSearch,
    useRerank, setUseRerank, useRewrite, setUseRewrite, useAgent, setUseAgent,
  } = settings;
  return (
    <div style={{ animation: "fadeUp 0.4s ease" }}>
      <div style={S.viewHead}>
        <div>
          <ViewTitle>Pipeline Config</ViewTitle>
          <p className="text-sm text-[var(--text)] md:text-base">Tune chunking, retrieval, and search strategy</p>
        </div>
      </div>

      <DocumentsLoadError docs={docs} />

      <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
        <div style={S.card}>
          <h3 style={S.cardTitle}>✂️ Chunking</h3>
          <div style={{ marginBottom: 14 }}>
            <label style={S.cfgLabel}>Chunk Size (chars)</label>
            <input type="range" min="200" max="1500" step="50" value={chunkSize}
              onChange={(e) => setChunkSize(Number(e.target.value))} style={{ width: "100%", accentColor: "var(--primary)" }} />
            <div style={S.cfgVal}>{chunkSize}</div>
          </div>
          <div>
            <label style={S.cfgLabel}>Overlap (chars)</label>
            <input type="range" min="0" max="300" step="25" value={chunkOverlap}
              onChange={(e) => setChunkOverlap(Number(e.target.value))} style={{ width: "100%", accentColor: "var(--primary)" }} />
            <div style={S.cfgVal}>{chunkOverlap}</div>
          </div>
          <div style={{ marginTop: 10, padding: "8px", background: "var(--surface2)", borderRadius: 4, fontSize: 12, color: "var(--text)", lineHeight: 1.5 }}>
            Smaller chunks = precise retrieval, less context. Larger = more context, may dilute relevance.
          </div>
        </div>

        <div style={S.card}>
          <h3 style={S.cardTitle}>🔍 Retrieval</h3>
          <div style={{ marginBottom: 14 }}>
            <label style={S.cfgLabel}>Top-K Results</label>
            <input type="range" min="1" max="15" step="1" value={topK}
              onChange={(e) => setTopK(Number(e.target.value))} style={{ width: "100%", accentColor: "var(--primary)" }} />
            <div style={S.cfgVal}>{topK}</div>
          </div>
          <div style={{ marginBottom: 14 }}>
            <label style={S.cfgLabel}>Minimum Match Score</label>
            <input type="range" min="0" max="0.8" step="0.05" value={similarityThreshold}
              onChange={(e) => setSimilarityThreshold(Number(e.target.value))} style={{ width: "100%", accentColor: "var(--accent)" }} />
            <div style={S.cfgVal}>{similarityThreshold.toFixed(2)}</div>
          </div>
          <div style={{ padding: "8px", background: "var(--surface2)", borderRadius: 4, fontSize: 12, color: "var(--text)", lineHeight: 1.5 }}>
            Chat leaves out chunks that score lower, in hybrid mode too. The score is 1 / (1 + vector distance): 1.00 is the
            same meaning, unrelated text is around 0.41, and 0.33 is the lowest possible, so a setting of 0.30 or less
            leaves nothing out.
          </div>
        </div>

        {/* NEW: Search Strategy card */}
        <div style={{ ...S.card, gridColumn: "1 / -1", borderColor: "color-mix(in srgb, var(--accent2) 20%, transparent)" }}>
          <h3 style={{ ...S.cardTitle, color: "var(--accent2)" }}>⚡ Search Strategy</h3>
          <div role="radiogroup" aria-label="Search strategy" className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
            {[
              {
                label: "Hybrid (Full-text + Vector)",
                value: true,
                desc: "Reciprocal Rank Fusion combines Postgres full-text keyword ranking with semantic vector similarity. Best for most queries — catches exact terms AND semantic meaning.",
                best: "Recommended for production",
              },
              {
                label: "Vector Only",
                value: false,
                desc: "Pure semantic search by distance between 768-dim embeddings. Better for highly conceptual queries where exact keyword matches don't matter.",
                best: "Pure semantic queries",
              },
            ].map((opt) => (
              <div
                key={opt.label}
                role="radio"
                aria-checked={useHybridSearch === opt.value}
                tabIndex={0}
                onClick={() => setUseHybridSearch(opt.value)}
                onKeyDown={onActivate(() => setUseHybridSearch(opt.value))}
                style={{
                  padding: 12, borderRadius: 10, cursor: "pointer",
                  border: `1px solid ${useHybridSearch === opt.value ? "var(--accent2)" : "var(--border)"}`,
                  background: useHybridSearch === opt.value ? "color-mix(in srgb, var(--accent2) 9%, transparent)" : "var(--surface2)",
                  transition: "all 0.2s ease",
                }}
              >
                <div style={{ display: "flex", gap: 8, alignItems: "center", marginBottom: 6 }}>
                  <div style={{
                    width: 12, height: 12, borderRadius: "50%",
                    border: `2px solid ${useHybridSearch === opt.value ? "var(--accent2)" : "var(--border2)"}`,
                    background: useHybridSearch === opt.value ? "var(--accent2)" : "transparent",
                    flexShrink: 0,
                  }} />
                  <span style={{ fontSize: 12, fontWeight: 700, color: "var(--text-bright)" }}>{opt.label}</span>
                </div>
                <p style={{ fontSize: 11, color: "var(--text)", lineHeight: 1.5, marginBottom: 6 }}>{opt.desc}</p>
                <span style={{ fontSize: 12, fontFamily: "var(--font-mono), ui-monospace, monospace", color: "var(--accent2)" }}>{opt.best}</span>
              </div>
            ))}
          </div>
          {/* RRF explanation */}
          <div style={{ marginTop: 10, padding: "10px 12px", background: "var(--surface2)", borderRadius: 4, fontSize: 12, color: "var(--text)", lineHeight: 1.6, fontFamily: "var(--font-mono), ui-monospace, monospace" }}>
            <span style={{ color: "var(--accent2)", fontWeight: 700 }}>RRF formula:</span>{" "}
            score(d) = Σ 1/(k + rank_i(d)) where k=60 — ranks are fused across the full-text and vector rankings.
            This is the same approach used by Elasticsearch&apos;s hybrid search.
          </div>

          {/* Advanced retrieval stages */}
          <div style={{ marginTop: 14 }}>
            <h4 style={{ fontSize: 12, fontWeight: 700, color: "var(--text-bright)", marginBottom: 8 }}>⚙️ Advanced retrieval stages (LLM-powered)</h4>
            <div className="grid grid-cols-1 gap-2.5 md:grid-cols-2">
              {[
                {
                  label: "LLM Reranking",
                  checked: useRerank,
                  toggle: () => setUseRerank((v) => !v),
                  desc: "Fetches 4× more candidates, then a listwise LLM pass re-orders them for precision against your question. Adds ~1-3s latency per query.",
                  best: "Boosts context precision",
                },
                {
                  label: "Query Rewriting",
                  checked: useRewrite,
                  toggle: () => setUseRewrite((v) => !v),
                  desc: "An LLM expands your question with synonyms and normalized terms before the vector and full-text search. The original question is still used for the answer.",
                  best: "Helps vague or short queries",
                },
                {
                  label: "Agent mode (corrective RAG)",
                  checked: useAgent,
                  toggle: () => setUseAgent((v) => !v),
                  desc: "A LangGraph agent splits multi-part questions into sub-searches, grades what came back, and runs one follow-up search if something is missing. Uses Top-K and hybrid; ignores reranking, rewriting and the threshold. 3–5 LLM calls per question.",
                  best: "For multi-hop & cross-document questions",
                },
              ].map((opt) => (
                <div
                  key={opt.label}
                  role="checkbox"
                  aria-checked={opt.checked}
                  tabIndex={0}
                  onClick={opt.toggle}
                  onKeyDown={onActivate(opt.toggle)}
                  style={{
                    padding: 12, borderRadius: 10, cursor: "pointer",
                    border: `1px solid ${opt.checked ? "var(--accent)" : "var(--border)"}`,
                    background: opt.checked ? "color-mix(in srgb, var(--accent) 9%, transparent)" : "var(--surface2)",
                    transition: "all 0.2s ease",
                  }}
                >
                  <div style={{ display: "flex", gap: 8, alignItems: "center", marginBottom: 6 }}>
                    <div style={{
                      width: 12, height: 12, borderRadius: 3,
                      border: `2px solid ${opt.checked ? "var(--accent)" : "var(--border2)"}`,
                      background: opt.checked ? "var(--accent)" : "transparent",
                      flexShrink: 0,
                    }} />
                    <span style={{ fontSize: 12, fontWeight: 700, color: "var(--text-bright)" }}>{opt.label}</span>
                  </div>
                  <p style={{ fontSize: 11, color: "var(--text)", lineHeight: 1.5, marginBottom: 6 }}>{opt.desc}</p>
                  <span style={{ fontSize: 12, fontFamily: "var(--font-mono), ui-monospace, monospace", color: "var(--accent)" }}>{opt.best}</span>
                </div>
              ))}
            </div>
          </div>
        </div>

        <div style={S.card}>
          <h3 style={S.cardTitle}>🧮 Embeddings</h3>
          {[
            ["Model", "gemini-embedding-001", "var(--primary)"],
            ["Dimensions", "768", "var(--accent)"],
            ["Runs", "Server, in batches", "var(--accent2)"],
            ["Provider", "Google Gemini", "var(--warn)"],
          ].map(([k, v, c]) => (
            <InfoRow key={k} label={k} value={v} color={c} />
          ))}
        </div>

        <div style={S.card}>
          <h3 style={S.cardTitle}>✨ Generation</h3>
          {[
            ["Endpoint", "POST /api/chat", "var(--primary)"],
            ["Body", "{ question, chunkIds }", "var(--accent)"],
            ["UI", "Live token stream", "var(--accent2)"],
            ["Secrets", "Server only", "var(--warn)"],
            ["Features", "Citations, Entities, Follow-ups", "var(--text)"],
          ].map(([k, v, c]) => (
            <InfoRow key={k} label={k} value={v} color={c} />
          ))}
        </div>

        <div style={S.card}>
          <h3 style={S.cardTitle}>🗄️ Persistence</h3>
          {[
            ["Storage", "Supabase", "var(--primary)"],
            ["Scope", "Your account (RLS)", "var(--accent)"],
            ["Documents", `${docs.totalDocuments} saved`, "var(--accent2)"],
            ["Vectors", `${docs.totalChunks} embeddings`, "var(--warn)"],
            ["Status", docs.synced ? "✓ Synced" : "Not saved", docs.synced ? "var(--accent)" : "var(--text)"],
          ].map(([k, v, c]) => (
            <InfoRow key={k} label={k} value={v} color={c} />
          ))}
          <button onClick={onClearAll} className="hov" style={{ ...S.btnDanger, width: "100%", marginTop: 10, textAlign: "center" }}>
            Clear All + Wipe Supabase
          </button>
        </div>

        <div style={{ ...S.card, gridColumn: "1 / -1", borderColor: "color-mix(in srgb, var(--primary) 20%, transparent)" }}>
          <h3 style={S.cardTitle}>📐 Pipeline Flow</h3>
          <div style={{ fontFamily: "var(--font-mono), ui-monospace, monospace", fontSize: 11, color: "var(--text)", lineHeight: 2.4, padding: "8px 0" }}>
            <span style={{ color: "var(--accent2)" }}>PDF/TXT/MD/CSV</span>{" → "}
            <span style={{ color: "var(--primary)" }}>Sentence Chunker</span>{" → "}
            <span style={{ color: "var(--accent)" }}>Batch Embeddings (768d)</span>{" → "}
            <span style={{ color: "var(--warn)" }}>Vector + Full-text Index</span>{" → "}
            <span style={{ color: "var(--accent2)" }}>Supabase</span>{" → "}
            <span style={{ color: "var(--danger)" }}>Hybrid Search (RRF)</span>{" → "}
            <span style={{ color: "var(--primary)" }}>Threshold Filter</span>{" → "}
            <span style={{ color: "var(--accent)" }}>Context Assembly</span>{" → "}
            <span style={{ color: "var(--accent2)" }}>Streaming Generation</span>
          </div>
        </div>
      </div>
    </div>
  );
}
