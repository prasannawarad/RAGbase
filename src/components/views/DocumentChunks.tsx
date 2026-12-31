import { useEffect, useRef, useState } from "react";
import { fetchDocumentChunks } from "@/lib/client/documents";
import type { StoredDocument } from "@/lib/client/types";
import type { VectorDoc } from "@/lib/vectorStore";

/** One expanded document's chunks. Fetched when the row opens, so the inspector never downloads the whole corpus. */
export default function DocumentChunks({
  doc,
  jumpToId,
  onJumped,
}: {
  doc: StoredDocument;
  /** Scroll this chunk into view once it is rendered. */
  jumpToId: string | null;
  onJumped: () => void;
}) {
  const [chunks, setChunks] = useState<VectorDoc[]>([]);
  const [failed, setFailed] = useState(false);
  const listRef = useRef<HTMLDivElement | null>(null);
  const onJumpedRef = useRef(onJumped);
  onJumpedRef.current = onJumped;

  // chunksDone changes while the document is still being embedded: pick up the new chunks.
  useEffect(() => {
    let cancelled = false;
    fetchDocumentChunks(doc.id)
      .then((loaded) => {
        if (cancelled) return;
        setChunks(loaded);
        setFailed(false);
      })
      .catch((e) => {
        console.error(`[API /api/documents/${doc.id}/chunks]`, e);
        if (!cancelled) setFailed(true);
      });
    return () => {
      cancelled = true;
    };
  }, [doc.id, doc.chunksDone]);

  useEffect(() => {
    if (!jumpToId || !chunks.some((c) => c.id === jumpToId)) return;
    const t = window.setTimeout(() => {
      listRef.current
        ?.querySelector(`[data-chunk-jump="${jumpToId}"]`)
        ?.scrollIntoView({ behavior: "smooth", block: "center" });
      onJumpedRef.current();
    }, 120);
    return () => clearTimeout(t);
  }, [jumpToId, chunks]);

  return (
    <div ref={listRef} style={{ padding: "8px 0" }}>
      {failed && <p style={{ padding: "6px 10px", fontSize: 11, color: "var(--danger)" }}>Could not load these chunks. Close and reopen the document to try again.</p>}
      {chunks.map((c) => (
        <div
          key={c.id}
          data-chunk-jump={c.id}
          style={{ padding: "6px 10px", marginBottom: 3, borderLeft: "2px solid var(--border)", fontSize: 11, color: "var(--text)", fontFamily: "var(--font-mono), ui-monospace, monospace", lineHeight: 1.4, overflowWrap: "anywhere" }}
        >
          <span style={{ color: "var(--primary)", fontWeight: 700 }}>#{c.metadata?.chunkIndex}</span>{" "}
          {c.text.substring(0, 200)}{c.text.length > 200 ? "…" : ""}
        </div>
      ))}
    </div>
  );
}
