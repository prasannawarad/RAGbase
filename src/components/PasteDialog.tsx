"use client";

import { useState } from "react";
import Dialog from "@/components/Dialog";
import { S } from "@/components/styles";

/** Owns the paste form's state so typing re-renders only this dialog, not the whole RAGBase tree. Mounted only while open, so it starts empty each time. */
export default function PasteDialog({ onSubmit, onClose }: { onSubmit: (name: string, text: string) => void; onClose: () => void }) {
  const [name, setName] = useState("");
  const [text, setText] = useState("");
  const canSubmit = text.trim().length > 0;
  return (
    <Dialog
      open
      title="Paste text"
      description="Add text straight to your knowledge base. It is chunked and embedded like an uploaded file."
      onClose={onClose}
      actions={
        <>
          <button type="button" className="hov btn-ghost" onClick={onClose}>
            Cancel
          </button>
          <button type="button" className="hov btn-pri" disabled={!canSubmit} style={{ opacity: canSubmit ? 1 : 0.5 }} onClick={() => onSubmit(name.trim(), text.trim())}>
            Add to knowledge base
          </button>
        </>
      }
    >
      <input value={name} onChange={(e) => setName(e.target.value)} placeholder="Name (optional)" aria-label="Document name" style={S.input} />
      <textarea
        value={text}
        onChange={(e) => setText(e.target.value)}
        placeholder="Paste your document text here…"
        aria-label="Document text"
        rows={8}
        style={{ ...S.input, resize: "vertical", minHeight: 140, lineHeight: 1.5 }}
      />
    </Dialog>
  );
}
