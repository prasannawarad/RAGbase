import { useRef } from "react";
import DocumentsLoadError from "@/components/DocumentsLoadError";
import MoreDocuments from "@/components/MoreDocuments";
import { S } from "@/components/styles";
import { ViewTitle } from "@/components/ui";
import DocumentRow from "@/components/views/DocumentRow";
import type { DocSummariesState } from "@/hooks/useDocSummaries";
import type { DocumentsState } from "@/hooks/useDocuments";
import { takeFiles } from "@/lib/client/files";
import { plural } from "@/lib/client/plural";

export default function DocumentsView({ docs, summaries, uploading, onFiles, onPaste, onRetry, onRemove, onClearAll }: {
  docs: DocumentsState;
  summaries: DocSummariesState;
  uploading: boolean;
  onFiles: (files: File[]) => void;
  onPaste: () => void;
  onRetry: (id: string) => void;
  onRemove: (doc: { id: string; name: string }) => void;
  onClearAll: () => void;
}) {
  const docFileInputRef = useRef<HTMLInputElement | null>(null);
  return (
    <div style={{ animation: "fadeUp 0.4s ease" }}>
      <div style={S.viewHead}>
        <div>
          <ViewTitle>Knowledge Base</ViewTitle>
          <p className="text-sm text-[var(--text)] md:text-base">
            {plural(docs.totalDocuments, "document")} · {plural(docs.totalChunks, "vector")} ·{" "}
            <span style={{ color: docs.synced ? "var(--accent)" : "var(--text)" }}>
              {docs.synced ? "✓ persisted" : "not saved"}
            </span>
          </p>
        </div>
        <div style={{ display: "flex", gap: 8 }}>
          <button onClick={() => docFileInputRef.current?.click()} disabled={uploading} className="hov" style={{ ...S.btnPri, opacity: uploading ? 0.4 : 1 }}>+ Add</button>
          <input ref={docFileInputRef} type="file" accept=".txt,.md,.csv,.pdf" multiple onChange={(e) => onFiles(takeFiles(e.target))} style={{ display: "none" }} />
          {docs.totalDocuments > 0 && (
            <button onClick={onClearAll} className="hov" style={S.btnDanger}>Clear All + DB</button>
          )}
        </div>
      </div>

      {docs.totalDocuments === 0 ? (
        docs.loadError ? (
          <DocumentsLoadError docs={docs} />
        ) : (
          <div style={{ ...S.card, textAlign: "center", padding: "40px 20px" }}>
            <div aria-hidden="true" style={{ fontSize: 32, marginBottom: 8 }}>📂</div>
            <p style={{ fontSize: 15, fontWeight: 650, color: "var(--text-bright)", marginBottom: 4 }}>No documents yet</p>
            <p style={{ fontSize: 13, color: "var(--text)", marginBottom: 16 }}>
              Upload a PDF, TXT, MD or CSV, or paste text, to start asking questions.
            </p>
            <div style={{ display: "flex", gap: 8, justifyContent: "center", flexWrap: "wrap" }}>
              <button type="button" onClick={() => docFileInputRef.current?.click()} disabled={uploading} className="hov" style={{ ...S.btnPri, opacity: uploading ? 0.4 : 1 }}>Upload files</button>
              <button type="button" onClick={onPaste} disabled={uploading} className="hov btn-ghost" style={{ opacity: uploading ? 0.4 : 1 }}>Paste text</button>
            </div>
          </div>
        )
      ) : (
        <div style={{ display: "grid", gridTemplateColumns: "minmax(0, 1fr)", gap: 10 }}>
          {docs.documents.map((doc, i) => (
            <DocumentRow
              key={doc.id}
              doc={doc}
              index={i}
              summary={summaries.summaries[doc.id]}
              summarizing={summaries.loading.has(doc.id)}
              onRetry={() => onRetry(doc.id)}
              onSummarize={() => void summaries.summarize(doc)}
              onRemove={() => onRemove(doc)}
            />
          ))}
          <MoreDocuments docs={docs} />
        </div>
      )}
    </div>
  );
}
