import { S } from "@/components/styles";
import { fileTypeIcon } from "@/components/ui";
import { plural } from "@/lib/client/plural";
import type { DocSummary, StoredDocument } from "@/lib/client/types";

export default function DocumentRow({
  doc,
  index,
  summary,
  summarizing,
  onRetry,
  onSummarize,
  onRemove,
}: {
  doc: StoredDocument;
  index: number;
  summary: DocSummary | undefined;
  summarizing: boolean;
  onRetry: () => void;
  onSummarize: () => void;
  onRemove: () => void;
}) {
  return (
    <div style={{ ...S.card, animation: `slideIn 0.3s ease ${(index % 50) * 0.04}s both` }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", flexWrap: "wrap", gap: 10 }}>
        <div style={{ flex: "1 1 220px", minWidth: 0 }}>
          <h3 style={{ fontSize: 15, fontWeight: 700, color: "var(--text-bright)", marginBottom: 6, overflowWrap: "anywhere" }}>
            {fileTypeIcon(doc.fileType)} {doc.name}
            {doc.pages && (
              <span style={{ marginLeft: 8, fontSize: 12, color: "var(--accent2)", fontFamily: "var(--font-mono), ui-monospace, monospace" }}>
                {plural(doc.pages, "page")}
              </span>
            )}
          </h3>
          <div style={{ display: "flex", gap: "4px 12px", fontSize: 12, color: "var(--text)", flexWrap: "wrap", alignItems: "center" }}>
            <span>{plural(doc.charCount, "char")}</span>
            <span>{plural(doc.wordCount, "word")}</span>
            <span>{plural(doc.chunks, "chunk")}</span>
            {doc.status && doc.status !== "indexed" && (
              <>
                {doc.status === "failed" ? (
                  <span className="chip chip-danger" style={{ minWidth: 0, borderRadius: 12 }}>
                    <span style={{ minWidth: 0, overflowWrap: "anywhere" }}>failed{doc.error ? ` — ${doc.error}` : ""}</span>
                    <button type="button" className="hov" style={{ textDecoration: "underline", fontWeight: 700 }} onClick={onRetry}>
                      Retry
                    </button>
                  </span>
                ) : (
                  <span className="chip chip-warn">
                    embedding {doc.chunksDone ?? 0}/{doc.chunks}…
                  </span>
                )}
              </>
            )}
            <span>avg {doc.avgChunkSize} chars/chunk</span>
            <span style={{ color: "var(--text)" }}>{doc.uploadedAt}</span>
          </div>
        </div>
        <div style={{ display: "flex", gap: 6, alignItems: "center" }}>
          {!summary && (
            <button
              onClick={onSummarize}
              className="hov"
              disabled={summarizing}
              style={{ ...S.btnOut, padding: "4px 10px", fontSize: 11 }}
            >
              {summarizing ? "Summarizing…" : "✨ Summarize"}
            </button>
          )}
          <button onClick={onRemove} className="hov" style={{ ...S.btnDanger, padding: "4px 10px", fontSize: 11 }}>
            Remove
          </button>
        </div>
      </div>

      {summary && (
        <div style={{ marginTop: 10, padding: "12px 14px", background: "var(--surface2)", borderRadius: 6, borderLeft: "2px solid var(--primary)", overflowWrap: "anywhere" }}>
          <p style={{ fontSize: 12, color: "var(--text-bright)", lineHeight: 1.5, marginBottom: 8 }}>
            {summary.summary}
          </p>
          <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
            {summary.topics?.map((t, ti) => (
              <span key={ti} style={{ fontSize: 12, padding: "2px 8px", borderRadius: 4, background: "color-mix(in srgb, var(--primary) 9%, transparent)", color: "var(--primary)", fontFamily: "var(--font-mono), ui-monospace, monospace" }}>{t}</span>
            ))}
            <span style={{ fontSize: 12, padding: "2px 8px", borderRadius: 4, background: "color-mix(in srgb, var(--accent2) 9%, transparent)", color: "var(--accent2)", fontFamily: "var(--font-mono), ui-monospace, monospace" }}>
              {summary.complexity}
            </span>
            <span style={{ fontSize: 12, padding: "2px 8px", borderRadius: 4, background: "color-mix(in srgb, var(--accent) 9%, transparent)", color: "var(--accent)", fontFamily: "var(--font-mono), ui-monospace, monospace" }}>
              {summary.sentiment}
            </span>
          </div>
        </div>
      )}

      <div style={{ marginTop: 8, padding: "8px 10px", background: "var(--surface2)", borderRadius: 4, fontSize: 11, color: "var(--text)", fontFamily: "var(--font-mono), ui-monospace, monospace", maxHeight: 60, overflow: "hidden", lineHeight: 1.5, overflowWrap: "anywhere" }}>
        {doc.preview}…
      </div>
    </div>
  );
}
