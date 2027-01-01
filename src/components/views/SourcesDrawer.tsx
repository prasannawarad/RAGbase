import { useEffect, useRef, type RefObject } from "react";
import { chunkScore, scoreTone } from "@/components/ui";
import { useModalKeys } from "@/hooks/useModalKeys";
import type { RetrievalResult } from "@/lib/retrievalResult";

/** Modal list of retrieved chunks: Esc closes, Tab is trapped, focus returns to the opener. Mounted only while open. */
export default function SourcesDrawer({
  sources,
  useHybridSearch,
  openerRef,
  onClose,
  onOpenChunk,
}: {
  sources: RetrievalResult[];
  useHybridSearch: boolean;
  openerRef: RefObject<HTMLElement | null>;
  onClose: () => void;
  onOpenChunk: (chunk: RetrievalResult) => void;
}) {
  const closeBtnRef = useRef<HTMLButtonElement | null>(null);
  const dialogRef = useRef<HTMLElement | null>(null);
  const lastFocusRef = useRef<HTMLElement | null>(null);

  useEffect(() => {
    const openerEl = openerRef.current;
    lastFocusRef.current = document.activeElement as HTMLElement | null;
    // Move focus into the dialog on open.
    queueMicrotask(() => closeBtnRef.current?.focus());
    return () => {
      // Restore focus to opener (or previous focus) on close.
      queueMicrotask(() => (openerEl ?? lastFocusRef.current)?.focus());
    };
  }, [openerRef]);

  useModalKeys(true, dialogRef, onClose);

  return (
    <>
      <div
        className="fixed inset-0 z-[60] bg-[var(--overlay)]"
        aria-hidden="true"
        onClick={onClose}
      />
      <aside
        className="
          fixed right-0 top-0 z-[70] h-full w-[min(420px,92vw)]
          border-l border-[var(--border)] bg-[var(--surface)]
          [box-shadow:var(--shadow-lg)]
        "
        role="dialog"
        aria-modal="true"
        aria-label="Sources"
        ref={dialogRef}
      >
        <div className="flex h-full flex-col">
          <div className="flex items-start justify-between gap-3 border-b border-[var(--border)] px-4 py-3">
            <div className="min-w-0">
              <div className="mono text-[11px] uppercase tracking-[0.18em] text-[var(--text)]">
                Sources · {sources.length}
              </div>
              <div className="mt-1 text-sm font-semibold text-[var(--text-bright)]">
                Retrieved chunks
              </div>
              <div className="mt-1 text-xs text-[var(--muted)]">
                {useHybridSearch ? "Hybrid fusion (full-text + vector → RRF)" : "Vector similarity"}
              </div>
            </div>
            <button
              type="button"
              onClick={onClose}
              ref={closeBtnRef}
              className="hov mono"
              style={{
                padding: "8px 10px",
                borderRadius: 12,
                border: "1px solid var(--border)",
                background: "var(--panel)",
                color: "var(--text-bright)",
                fontSize: 11,
              }}
            >
              Close (Esc)
            </button>
          </div>

          <div className="flex-1 overflow-y-auto px-3 py-3">
            {sources.length === 0 ? (
              <div className="rounded-xl border border-[var(--border)] bg-[var(--panel)] p-4 text-sm text-[var(--text)]">
                Ask a question to generate sources.
              </div>
            ) : (
              <div className="flex flex-col gap-2">
                {sources.map((c, i) => (
                  <button
                    key={c.id}
                    type="button"
                    onClick={() => {
                      onClose();
                      onOpenChunk(c);
                    }}
                    className="hov"
                    style={{
                      textAlign: "left",
                      padding: "10px 12px",
                      borderRadius: 16,
                      border: "1px solid var(--border)",
                      background:
                        i === 0
                          ? "linear-gradient(180deg, var(--primary-soft), var(--panel))"
                          : "var(--panel)",
                      color: "var(--text-bright)",
                    }}
                  >
                    <div className="flex items-center justify-between gap-3">
                      <div className="min-w-0">
                        <div className="mono text-[11px] text-[var(--text)] [overflow-wrap:anywhere]">
                          [Source {i + 1}] · {c.documentName} · #{c.chunkIndex}
                        </div>
                      </div>
                      {(() => {
                        const v = chunkScore(c, useHybridSearch);
                        const t = scoreTone(v);
                        return (
                          <div className="flex shrink-0 flex-col items-end gap-1">
                            <span className={`chip ${t.chip}`} title="Match score: 1 / (1 + vector distance to your question)">
                              {t.label} · {(v * 100) | 0}%
                            </span>
                            {useHybridSearch && (
                              <span className="mono text-[11px] text-[var(--muted)]" title="Keyword (full-text) score">
                                kw {c.bm25Score?.toFixed(2) ?? "—"}
                              </span>
                            )}
                          </div>
                        );
                      })()}
                    </div>
                    <div className="mt-2 text-xs leading-relaxed text-[var(--text)] [overflow-wrap:anywhere]">
                      {c.contentSnippet}
                    </div>
                  </button>
                ))}
              </div>
            )}
          </div>
        </div>
      </aside>
    </>
  );
}
