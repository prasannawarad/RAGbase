"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Dialog from "@/components/Dialog";
import PasteDialog from "@/components/PasteDialog";
import ProcessingPanel from "@/components/ProcessingPanel";
import Sidebar from "@/components/Sidebar";
import { S } from "@/components/styles";
import ThemeToggle from "@/components/ThemeToggle";
import AnalyticsView from "@/components/views/AnalyticsView";
import ChatView from "@/components/views/ChatView";
import ChunksView from "@/components/views/ChunksView";
import DocumentsView from "@/components/views/DocumentsView";
import PipelineView from "@/components/views/PipelineView";
import UploadView from "@/components/views/UploadView";
import { useChat } from "@/hooks/useChat";
import { useChunkInspector } from "@/hooks/useChunkInspector";
import { useDocSummaries } from "@/hooks/useDocSummaries";
import { useDocuments } from "@/hooks/useDocuments";
import { UPLOAD_BUSY, useIngestion } from "@/hooks/useIngestion";
import { useModalKeys } from "@/hooks/useModalKeys";
import { useRetrievalSettings } from "@/hooks/useRetrievalSettings";
import { VIEWS, type View } from "@/lib/client/views";
import type { RetrievalResult } from "@/lib/retrievalResult";

/**
 * App shell: owns navigation, dialogs and the error bar, and wires the hooks (state + API calls) to the
 * views (markup). Hooks live here rather than in the views so chat, search results and uploads survive
 * switching tabs.
 */
export default function RAGBase() {
  const [view, setView] = useState<View>(VIEWS.UPLOAD);
  const [error, setError] = useState("");
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const sidebarRef = useRef<HTMLDivElement>(null);
  const menuButtonRef = useRef<HTMLButtonElement>(null);
  const [pasteOpen, setPasteOpen] = useState(false);
  const [confirmClearOpen, setConfirmClearOpen] = useState(false);
  const [removing, setRemoving] = useState<{ id: string; name: string } | null>(null);
  /** The user picked a view since the app (or the current upload) started: don't pull them to Chat when it finishes. */
  const navigated = useRef(false);
  const navigate = (next: View) => {
    navigated.current = true;
    setView(next);
  };
  const openChat = useCallback(() => {
    if (!navigated.current) setView(VIEWS.CHAT);
  }, []);

  /** Take down an error that no longer applies, unless a newer message has replaced it. */
  const resolveError = useCallback((shown: string, rest = "") => setError((now) => (now === shown ? rest : now)), []);

  const settings = useRetrievalSettings();
  const { useHybridSearch } = settings;
  // The inspector and the chart list every document; the other views work from pages and server totals.
  const docs = useDocuments({ needAll: view === VIEWS.CHUNKS || view === VIEWS.ANALYTICS, onError: setError, onLoaded: openChat });
  const ingestion = useIngestion({ docs, settings, onError: setError, onResolved: resolveError, onComplete: openChat });
  const chat = useChat({ settings, visible: view === VIEWS.CHAT, onError: setError });
  const inspector = useChunkInspector({ useHybridSearch, onError: setError });
  const summaries = useDocSummaries({ onError: setError, onResolved: resolveError });

  useEffect(() => {
    if (!sidebarOpen) return;
    const prev = document.body.style.overflow;
    document.body.style.overflow = "hidden";
    const menuButton = menuButtonRef.current;
    // The panel, not its first button: with reduced motion its content becomes visible a frame later.
    sidebarRef.current?.focus();
    // From tablet width up the sidebar is always there and no longer a menu.
    const wide = window.matchMedia("(min-width: 768px)");
    const close = () => setSidebarOpen(false);
    wide.addEventListener("change", close);
    return () => {
      document.body.style.overflow = prev;
      wide.removeEventListener("change", close);
      menuButton?.focus();
    };
  }, [sidebarOpen]);
  useModalKeys(sidebarOpen, sidebarRef, () => setSidebarOpen(false));

  const openChunk = (chunk: RetrievalResult) => {
    inspector.jumpTo(chunk);
    navigate(VIEWS.CHUNKS);
  };

  const uploadFiles = (files: File[]) => {
    if (!ingestion.busy) navigated.current = false;
    void ingestion.uploadFiles(files);
  };
  const openPaste = () => (ingestion.busy ? setError(UPLOAD_BUSY) : setPasteOpen(true)); // before any text is typed
  const askClearAll = () => setConfirmClearOpen(true);

  // Deleting removes the button that had focus. Move it to the content, or keyboard users restart at the page top.
  const contentRef = useRef<HTMLDivElement>(null);
  const deleting = useRef(false);
  useEffect(() => {
    if (!deleting.current || document.activeElement !== document.body) return;
    deleting.current = false;
    contentRef.current?.focus({ preventScroll: true });
  }, [docs.documents, view]);

  const removeDocument = async () => {
    if (!removing) return;
    const { id } = removing;
    setRemoving(null);
    deleting.current = true;
    if (await docs.remove(id)) inspector.forgetDocument(id);
    else deleting.current = false;
  };

  const clearAll = async () => {
    setConfirmClearOpen(false);
    deleting.current = true;
    if (!(await docs.removeAll())) {
      deleting.current = false;
      return;
    }
    chat.reset();
    summaries.reset();
    inspector.reset();
    setView(VIEWS.UPLOAD);
  };

  return (
    <div
      className="ragbase app-shell flex min-h-0 overflow-hidden bg-transparent font-sans text-[var(--text)] transition-all duration-200"
    >
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-40 bg-[var(--overlay)] md:hidden"
          aria-hidden="true"
          onClick={() => setSidebarOpen(false)}
        />
      )}

      {/* The closed phone menu is invisible, not just off screen, so Tab and screen readers skip it. */}
      <div
        ref={sidebarRef}
        tabIndex={-1}
        role={sidebarOpen ? "dialog" : undefined}
        aria-modal={sidebarOpen || undefined}
        aria-label={sidebarOpen ? "Menu" : undefined}
        className={`
          fixed inset-y-0 left-0 z-50 flex h-full w-64 shrink-0 flex-col overflow-hidden outline-none
          border-r border-[var(--border)] bg-[var(--surface)]
          duration-300 ease-out
          ${sidebarOpen ? "translate-x-0 transition-transform" : "invisible -translate-x-full transition-[transform,visibility]"}
          md:visible md:static md:inset-auto md:z-auto md:translate-x-0
        `}
      >
        <Sidebar
          docs={docs}
          settings={settings}
          queryCount={chat.queryLog.length}
          view={view}
          onNavigate={(next) => {
            navigate(next);
            setSidebarOpen(false);
          }}
        />
      </div>

      {/* ─── Main ─── */}
      <div className="flex h-full min-h-0 flex-1 flex-col">
        <div className="mobile-bar flex shrink-0 items-center justify-between border-b border-[var(--border)] bg-[var(--surface)] px-4 pb-3 md:hidden">
          <span className="font-display text-lg font-semibold tracking-tight text-[var(--text-bright)]">RAGBase</span>
          <div className="flex items-center gap-1">
            <ThemeToggle />
            <button
            ref={menuButtonRef}
            type="button"
            aria-expanded={sidebarOpen}
            className="inline-flex h-10 w-10 items-center justify-center text-lg text-[var(--text-bright)] transition-all duration-200"
            onClick={() => setSidebarOpen((prev) => !prev)}
            aria-label={sidebarOpen ? "Close menu" : "Open menu"}
          >
            ☰
          </button>
          </div>
        </div>
        <div className="border-b border-[var(--border)]" />
        <div className="flex min-h-0 flex-1 flex-col overflow-hidden">
          <div className="flex min-h-0 flex-1 flex-col overflow-y-auto overflow-x-hidden">
            {/* shrink-0: the panel must grow with its content, or the opaque surface ends while content keeps going. */}
            <div
              className="
                flex min-h-full shrink-0 flex-col rounded-none border border-[var(--border)] bg-[var(--surface)]
                [box-shadow:var(--shadow)]
                md:rounded-xl
              "
            >
              <div
                ref={contentRef}
                tabIndex={-1}
                className="mx-auto flex w-full max-w-4xl flex-1 flex-col space-y-6 break-words px-4 pt-6 pb-6 outline-none sm:px-6 lg:px-8"
              >
                {error && (
                  <div className="break-words" style={S.errorBar}>
                    <span>⚠️</span>
                    <span role="alert" style={{ flex: 1, minWidth: 0, overflowWrap: "anywhere", maxHeight: "40dvh", overflowY: "auto" }}>{error}</span>
                    <button onClick={() => setError("")} style={{ background: "none", border: "none", color: "var(--danger)", cursor: "pointer" }}>✕</button>
                  </div>
                )}

                {/* ─── Documents fetch loading ─── */}
                {docs.loading && (
                  <div role="status" aria-label="Loading documents" style={{ ...S.card, marginBottom: 12 }}>
                    <div className="skeleton" style={{ height: 14, width: "40%", marginBottom: 12 }} />
                    <div className="skeleton" style={{ height: 10, width: "85%", marginBottom: 8 }} />
                    <div className="skeleton" style={{ height: 10, width: "60%" }} />
                  </div>
                )}

                {ingestion.processing && <ProcessingPanel ingestion={ingestion} />}

                {view === VIEWS.UPLOAD && !ingestion.processing && (
                  <UploadView docs={docs} settings={settings} onFiles={uploadFiles} onPaste={openPaste} />
                )}
                {view === VIEWS.DOCUMENTS && (
                  <DocumentsView
                    docs={docs}
                    summaries={summaries}
                    uploading={ingestion.busy}
                    onFiles={uploadFiles}
                    onPaste={openPaste}
                    onRetry={ingestion.retry}
                    onRemove={setRemoving}
                    onClearAll={askClearAll}
                  />
                )}
                {view === VIEWS.CHAT && (
                  <ChatView chat={chat} docs={docs} useHybridSearch={useHybridSearch} onOpenChunk={openChunk} />
                )}
                {view === VIEWS.CHUNKS && (
                  <ChunksView docs={docs} inspector={inspector} useHybridSearch={useHybridSearch} />
                )}
                {view === VIEWS.ANALYTICS && <AnalyticsView docs={docs} queryLog={chat.queryLog} />}
                {view === VIEWS.PIPELINE && <PipelineView docs={docs} settings={settings} onClearAll={askClearAll} />}
              </div>
              <footer
                className={`
                  ${view === VIEWS.CHAT ? "hidden md:block" : ""}
                  border-t border-[var(--border)]
                  bg-[var(--surface2)]
                  px-6 py-3
                  text-center text-xs text-[var(--muted)]
                `}
              >
                Built by Prasanna Warad · RAGBase · Backend /api/ingest + /api/retrieve + /api/chat · Hybrid full-text + vector · Supabase pgvector
              </footer>
            </div>
          </div>
        </div>
      </div>

      {pasteOpen && (
        <PasteDialog
          onSubmit={(name, text) => {
            setPasteOpen(false);
            navigated.current = false;
            ingestion.submitText(name, text);
          }}
          onClose={() => setPasteOpen(false)}
        />
      )}

      <Dialog
        open={removing !== null}
        title="Remove document?"
        description={`This permanently deletes "${removing?.name}" and its chunks. It cannot be undone.`}
        onClose={() => setRemoving(null)}
        actions={
          <>
            <button type="button" className="hov btn-ghost" onClick={() => setRemoving(null)}>
              Cancel
            </button>
            <button type="button" className="hov" style={S.btnDanger} onClick={removeDocument}>
              Remove
            </button>
          </>
        }
      />

      <Dialog
        open={confirmClearOpen}
        title="Clear everything?"
        description="This permanently deletes all your documents and chunks from Supabase. It cannot be undone."
        onClose={() => setConfirmClearOpen(false)}
        actions={
          <>
            <button type="button" className="hov btn-ghost" onClick={() => setConfirmClearOpen(false)}>
              Cancel
            </button>
            <button type="button" className="hov" style={S.btnDanger} onClick={clearAll}>
              Yes, delete all
            </button>
          </>
        }
      />
    </div>
  );
}
