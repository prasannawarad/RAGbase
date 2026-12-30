import { S } from "@/components/styles";
import type { DocumentsState } from "@/hooks/useDocuments";

/**
 * Shown under a document list while pages remain: a "Load more" button, or progress when the view loads
 * them all by itself (`auto`). Renders nothing once everything is loaded.
 */
export default function MoreDocuments({ docs, auto = false }: { docs: DocumentsState; auto?: boolean }) {
  if (!docs.hasMore) return null;
  const count = `${docs.documents.length} of ${docs.totalDocuments}`;
  const button = (label: string) => (
    <button type="button" className="hov" style={S.btnOut} disabled={docs.loadingMore} onClick={() => void docs.loadMore()}>
      {label}
    </button>
  );
  return (
    <div role="status" style={{ display: "flex", flexWrap: "wrap", justifyContent: "center", alignItems: "center", gap: 10, padding: "10px 0", fontSize: 12, color: "var(--text)" }}>
      {docs.moreError ? (
        <>
          <span style={{ color: "var(--danger)" }}>Showing {count} documents. The rest could not be loaded.</span>
          {button("Retry")}
        </>
      ) : auto ? (
        <span>Loading documents… {count}</span>
      ) : (
        button(docs.loadingMore ? "Loading…" : `Load more (${count})`)
      )}
    </div>
  );
}
