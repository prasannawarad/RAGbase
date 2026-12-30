import { S } from "@/components/styles";
import type { DocumentsState } from "@/hooks/useDocuments";

export default function DocumentsLoadError({ docs: { loadError, loading, load } }: { docs: DocumentsState }) {
  if (!loadError) return null;
  return (
    <div
      style={{
        ...S.card,
        marginBottom: 16,
        border: "1px solid color-mix(in srgb, var(--danger) 35%, transparent)",
        background: "var(--danger-bg)",
      }}
    >
      <h3 style={{ fontSize: 15, fontWeight: 700, color: "var(--danger)", marginBottom: 10 }}>
        ⚠️ Failed to load documents
      </h3>
      <p style={{ fontSize: 13, color: "var(--text-bright)", lineHeight: 1.55, marginBottom: 14 }}>{loadError}</p>
      <button
        type="button"
        onClick={() => void load()}
        disabled={loading}
        className="hov"
        style={{
          ...S.btnOut,
          borderColor: "var(--danger)",
          color: "var(--danger)",
          opacity: loading ? 0.65 : 1,
          cursor: loading ? "wait" : "pointer",
        }}
      >
        {loading ? "Loading…" : "Retry"}
      </button>
    </div>
  );
}
