import { S } from "@/components/styles";
import type { IngestionState } from "@/hooks/useIngestion";

export default function ProcessingPanel({ ingestion: { step, progress, log, stopState, stop } }: { ingestion: IngestionState }) {
  return (
    <div style={{ padding: "40px 20px", animation: "fadeUp 0.4s ease" }}>
      <div style={{ maxWidth: 500, margin: "0 auto", textAlign: "center" }}>
        <div style={{ ...S.logoGem, width: 52, height: 52, fontSize: 24, margin: "0 auto 18px", animation: "glow 2s ease infinite" }}>R</div>
        <h3 style={{ fontSize: 16, fontWeight: 700, color: "var(--text-bright)", marginBottom: 6 }}>Processing Pipeline</h3>
        <p style={{ fontSize: 13, color: "var(--primary)", fontFamily: "var(--font-mono), ui-monospace, monospace", marginBottom: 16, overflowWrap: "anywhere" }}>{step}</p>
        <div style={S.progressTrack}>
          <div style={{ ...S.progressFill, width: `${progress}%` }} />
        </div>
        <p style={{ fontSize: 11, color: "var(--text)", marginTop: 6 }}>{progress}%</p>
        {stopState !== "none" && (
          <button type="button" className="hov" style={{ ...S.btnOut, marginTop: 12 }} disabled={stopState === "stopping"} onClick={stop}>
            {stopState === "stopping" ? "Stopping after this file…" : "Stop uploading"}
          </button>
        )}
        <div style={{ marginTop: 20, background: "var(--surface)", border: "1px solid var(--border)", borderRadius: 8, padding: "12px 14px", textAlign: "left", maxHeight: 180, overflowY: "auto" }}>
          <div style={{ fontSize: 12, fontWeight: 700, color: "var(--primary)", marginBottom: 8, textTransform: "uppercase", fontFamily: "var(--font-mono), ui-monospace, monospace" }}>
            Pipeline Log
          </div>
          {log.map((l, i) => (
            <div key={i} style={{ fontSize: 11, color: l.msg.startsWith("ERROR") ? "var(--danger)" : "var(--text)", marginBottom: 3, fontFamily: "var(--font-mono), ui-monospace, monospace", lineHeight: 1.4, overflowWrap: "anywhere" }}>
              <span style={{ color: "var(--border2)", marginRight: 6 }}>{l.time}</span>{l.msg}
            </div>
          ))}
        </div>
      </div>
    </div>
  );
}
