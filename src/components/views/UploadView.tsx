import { useRef } from "react";
import DocumentsLoadError from "@/components/DocumentsLoadError";
import { S } from "@/components/styles";
import { onActivate } from "@/components/ui";
import type { DocumentsState } from "@/hooks/useDocuments";
import type { RetrievalSettings } from "@/hooks/useRetrievalSettings";
import { takeFiles } from "@/lib/client/files";

export default function UploadView({ docs, settings: { chunkSize, chunkOverlap }, onFiles, onPaste }: {
  docs: DocumentsState;
  settings: RetrievalSettings;
  onFiles: (files: File[]) => void;
  onPaste: () => void;
}) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  return (
    <div className="reveal w-full" style={{ ["--d" as string]: "320ms" }}>
      <div className="reveal hero mt-4 mb-6 space-y-4 text-center" style={{ animation: "none", ["--d" as string]: "0ms" }}>
        <div className="kicker">Document intelligence workspace</div>
        <h1 className="font-display text-4xl font-medium leading-[1.08] tracking-tight text-[var(--text-bright)] sm:text-6xl">
          Ask your docs.
          <br />
          <em className="accent-italic">Prove every claim.</em>
        </h1>
        <p className="mx-auto max-w-2xl text-sm text-[var(--text)] sm:text-base">
          Upload a corpus, run hybrid retrieval, and get streaming answers with clickable citations.
        </p>
        <div className="flex flex-wrap items-center justify-center gap-2">
          <span className="chip chip-info">⚡ Hybrid search</span>
          <span className="chip chip-ok">✓ Cited answers</span>
          <span className="chip chip-warn">🔒 Private to your account</span>
        </div>
      </div>

      <DocumentsLoadError docs={docs} />

      {!docs.loadError && !docs.loading && docs.totalDocuments === 0 && (
        <div className="mx-auto mb-5 max-w-2xl rounded-xl border border-[var(--border)] bg-[var(--panel)] px-4 py-3 text-center">
          <span className="mono text-[11px] text-[var(--text)]">
            No documents indexed yet. Drop files to start building your knowledge base.
          </span>
        </div>
      )}

      <input
        ref={fileInputRef}
        type="file"
        accept=".txt,.md,.csv,.pdf"
        multiple
        onChange={(e) => onFiles(takeFiles(e.target))}
        style={{ display: "none" }}
      />

      <div
        className="
          dropzone mx-auto w-full max-w-2xl cursor-pointer
          rounded-2xl p-8 text-center
          border border-dashed border-[var(--border)]
          bg-[var(--surface)]
          [box-shadow:var(--shadow-lg)]
          transition duration-200
          hover:border-[var(--border2)]
        "
        role="button"
        tabIndex={0}
        aria-label="Upload documents: drop files here or press Enter to browse"
        // Highlight via a data attribute (styled in globals.css) rather than React state, so dragging
        // over the zone doesn't re-render the whole component.
        onDragOver={(e) => {
          e.preventDefault();
          e.currentTarget.dataset.drag = "1";
        }}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node | null)) delete e.currentTarget.dataset.drag;
        }}
        onDrop={(e) => {
          delete e.currentTarget.dataset.drag;
          e.preventDefault();
            onFiles(Array.from(e.dataTransfer.files));
        }}
        onClick={() => fileInputRef.current?.click()}
        onKeyDown={onActivate(() => fileInputRef.current?.click())}
        style={{ marginBottom: 12 }}
      >
        <div className="mx-auto mb-4 flex h-12 w-12 items-center justify-center rounded-2xl border border-[var(--border)] bg-[var(--panel)] text-[var(--text-bright)] [box-shadow:var(--shadow-lg)]">
          <span className="mono text-sm">KB</span>
        </div>
        <h3 className="text-base font-semibold text-[var(--text-bright)] md:text-lg" style={{ marginBottom: 6 }}>
          Drop files to index
        </h3>
        <p className="text-sm text-[var(--text)] md:text-base">
          PDF, TXT, MD, CSV — multiple files supported.
        </p>
        <div style={{ marginTop: 12, display: "flex", justifyContent: "center", gap: 6 }}>
          {["PDF", "TXT", "MD", "CSV"].map((t) => (
            <span
              key={t}
              className="mono"
              style={{
                fontSize: 12,
                padding: "3px 10px",
                borderRadius: 999,
                background: "var(--panel)",
                border: "1px solid var(--border)",
                color: "var(--text)",
              }}
            >
              {t}
            </span>
          ))}
        </div>
      </div>

      <div style={{ textAlign: "center", margin: "14px 0" }}>
        <button onClick={onPaste} className="hov btn-ghost">
          Paste text
        </button>
      </div>

      {/* Architecture overview */}
      <div style={{ ...S.card, marginTop: 24 }}>
        <h3 style={S.cardTitle}>Architecture</h3>
        <div
          className="
            grid
            gap-5
            grid-cols-1
            sm:grid-cols-2
            lg:grid-cols-3
          "
        >
          {[
            { icon: "📕", title: "PDF + Text", desc: "pdf.js extraction, TXT/MD/CSV. Multi-file batch." },
            { icon: "✂️", title: "Chunk", desc: `Sentence-aware splitting (~${chunkSize} chars, ${chunkOverlap} overlap)` },
            { icon: "🧮", title: "Embed", desc: "768-dim Gemini embeddings, made on the server" },
            { icon: "🗄️", title: "Index + Persist", desc: "Supabase: pgvector + Postgres full-text index" },
            { icon: "⚡", title: "Hybrid Search", desc: "Full-text + vector ranks, Reciprocal Rank Fusion" },
            { icon: "🌊", title: "Stream Generate", desc: "Live streaming answers with [Source N] citations" },
          ].map((s, i) => (
            <div
              key={i}
              className="
                min-w-0 flex gap-2
                p-4
                rounded-xl
                bg-[var(--panel)]
                border border-[var(--border)]
                hover:bg-[var(--panel-hover)]
                transition
              "
            >
              <span className="shrink-0" style={{ fontSize: 18 }}>{s.icon}</span>
              <div className="min-w-0">
                <div style={{ fontSize: 11, fontWeight: 700, color: "var(--text-bright)", marginBottom: 2 }}>{s.title}</div>
                <div className="break-words" style={{ fontSize: 12, color: "var(--text)", lineHeight: 1.4 }}>{s.desc}</div>
              </div>
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
