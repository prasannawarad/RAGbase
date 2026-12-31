import { beforeEach, describe, expect, it, vi } from "vitest";
import {
  processDocument,
  type ChunkWrite,
  type DocRow,
  type IngestStore,
  type StagedChunk,
  INTERRUPTED_ERROR,
  STAGING_GRACE_MS,
  UNREPAIRABLE_ERROR,
  visibleStatus,
} from "@/lib/ingestWorker";
import { INGEST_ERRORS } from "@/lib/ingestErrors";
import { chunkText } from "@/lib/chunker";
import { contentHash, joinChunks, splitRawText } from "@/lib/ingestStore";

/** In-memory IngestStore that mimics the database semantics the worker relies on. */
function fakeStore(initial: Partial<DocRow> & { chunks?: string[] }) {
  const texts = initial.chunks ?? ["a", "b", "c", "d", "e"];
  const doc: DocRow = {
    id: "doc1",
    name: "doc.txt",
    status: "queued",
    chunk_count: texts.length,
    chunks_done: 0,
    error: null,
    updated_at: new Date().toISOString(),
    ...initial,
  };
  const staged: (StagedChunk & { claimed: boolean })[] = texts.map((content, i) => ({
    id: `s${i}`,
    chunk_index: i,
    content,
    attempts: 0,
    claimed: false,
  }));
  const written = new Map<number, ChunkWrite>();
  const calls = { claim: 0, release: 0, reset: 0 };
  /** false = the stored text cannot be split back into the same chunks. */
  const text = { usable: true };

  const store: IngestStore = {
    getDocument: async (id) => (id === doc.id ? { ...doc } : null),
    claimBatch: async (_id, limit) => {
      calls.claim++;
      const rows = staged.filter((r) => !r.claimed).slice(0, limit);
      rows.forEach((r) => {
        r.claimed = true;
        r.attempts += 1;
      });
      return rows.map(({ claimed: _c, ...r }) => ({ ...r }));
    },
    writeChunks: async (_d, rows) => rows.forEach((r) => written.set(r.chunk_index, r)),
    deleteStaged: async (ids) => {
      for (const id of ids) staged.splice(staged.findIndex((r) => r.id === id), 1);
    },
    releaseClaims: async (ids) => {
      calls.release++;
      staged.filter((r) => ids.includes(r.id)).forEach((r) => (r.claimed = false));
    },
    resetStaged: async () => {
      calls.reset++;
      staged.forEach((r) => {
        r.attempts = 0;
        r.claimed = false;
      });
    },
    countStaged: async () => staged.length,
    countChunks: async () => written.size,
    updateDocument: async (_id, patch, opts) => {
      if (opts?.unlessIndexed && doc.status === "indexed") return;
      Object.assign(doc, patch, { updated_at: new Date().toISOString() });
    },
    restageMissing: async () => {
      const present = new Set([...written.keys(), ...staged.map((r) => r.chunk_index)]);
      if (present.size < texts.length && !text.usable) return false;
      texts.forEach((content, i) => {
        if (!present.has(i)) staged.push({ id: `r${i}`, chunk_index: i, content, attempts: 0, claimed: false });
      });
      return true;
    },
  };
  return { store, doc, staged, written, calls, text };
}

const okEmbed = vi.fn(async (texts: string[]) => texts.map(() => [0.1, 0.2]));

beforeEach(() => {
  okEmbed.mockClear();
});

describe("processDocument", () => {
  it("returns null for an unknown / invisible document", async () => {
    const { store } = fakeStore({});
    expect(await processDocument({ ...store, getDocument: async () => null }, "nope", { embed: okEmbed })).toBeNull();
  });

  it("embeds every chunk in small batches and finishes as indexed", async () => {
    const { store, doc, written, staged } = fakeStore({ chunks: Array.from({ length: 20 }, (_, i) => `t${i}`) });
    const r = await processDocument(store, "doc1", { embed: okEmbed, batchSize: 8 });
    expect(r).toMatchObject({ status: "indexed", chunksDone: 20, chunkCount: 20 });
    expect(written.size).toBe(20);
    expect(staged).toHaveLength(0);
    expect(doc.status).toBe("indexed");
    expect(okEmbed).toHaveBeenCalledTimes(3); // 8 + 8 + 4
    expect(Math.max(...okEmbed.mock.calls.map((c) => c[0].length))).toBeLessThanOrEqual(8);
  });

  it("is a no-op for an already indexed document", async () => {
    const { store, written } = fakeStore({ status: "indexed", chunks_done: 5 });
    for (let i = 0; i < 5; i++) written.set(i, { chunk_index: i, content: "x", embedding: [1] });
    const r = await processDocument(store, "doc1", { embed: okEmbed });
    expect(r).toMatchObject({ status: "indexed", chunksDone: 5 });
    expect(okEmbed).not.toHaveBeenCalled();
  });

  it("a transient embedding failure releases the claim and reports a retry, not a failure", async () => {
    const { store, doc, staged, calls } = fakeStore({});
    const embed = vi.fn().mockRejectedValueOnce(new Error("429 quota"));
    const r = await processDocument(store, "doc1", { embed });
    expect(r).toMatchObject({ status: "processing", retrying: true, error: INGEST_ERRORS.other });
    expect(doc.status).toBe("processing");
    expect(calls.release).toBe(1);
    expect(staged.every((s) => !s.claimed)).toBe(true); // claimable again
    expect(staged).toHaveLength(5); // nothing lost

    // next call succeeds from where it left off
    const r2 = await processDocument(store, "doc1", { embed: okEmbed });
    expect(r2).toMatchObject({ status: "indexed", chunksDone: 5 });
  });

  it("marks the document failed after the attempt limit and keeps the staged text", async () => {
    const { store, doc, staged } = fakeStore({ chunks: ["only"] });
    const embed = vi.fn().mockRejectedValue(new Error("gemini down"));
    let r;
    for (let i = 0; i < 3; i++) r = await processDocument(store, "doc1", { embed, maxAttempts: 3 });
    expect(r).toMatchObject({ status: "failed", error: INGEST_ERRORS.other });
    expect(doc.status).toBe("failed");
    expect(doc.error).toBe(INGEST_ERRORS.other);
    expect(staged).toHaveLength(1); // retained for a manual retry
  });

  it("a failed document stays failed unless retry is requested", async () => {
    const { store, calls } = fakeStore({ status: "failed", error: "gemini down" });
    const r = await processDocument(store, "doc1", { embed: okEmbed });
    expect(r).toMatchObject({ status: "failed", error: "gemini down" });
    expect(calls.claim).toBe(0);
    expect(okEmbed).not.toHaveBeenCalled();
  });

  it("retry resets attempts and finishes the document", async () => {
    const { store, doc, calls } = fakeStore({ status: "failed", error: "gemini down" });
    const r = await processDocument(store, "doc1", { embed: okEmbed, retry: true });
    expect(calls.reset).toBe(1);
    expect(r).toMatchObject({ status: "indexed", chunksDone: 5 });
    expect(doc.error).toBeNull();
  });

  it("reports 'processing' (not indexed) when another worker holds the remaining rows", async () => {
    const { store, staged } = fakeStore({ status: "processing" });
    staged.forEach((s) => (s.claimed = true)); // someone else's live lease
    const r = await processDocument(store, "doc1", { embed: okEmbed });
    expect(r).toMatchObject({ status: "processing", chunksDone: 0 });
    expect(okEmbed).not.toHaveBeenCalled();
  });

  it("stops at the time budget and leaves the rest for the next call", async () => {
    const { store } = fakeStore({ chunks: Array.from({ length: 30 }, (_, i) => `t${i}`) });
    let t = 0;
    const r = await processDocument(store, "doc1", {
      embed: okEmbed,
      batchSize: 8,
      budgetMs: 1000,
      now: () => (t += 600), // each loop check advances the clock
    });
    expect(r?.status).toBe("processing");
    expect(r!.chunksDone).toBeGreaterThan(0);
    expect(r!.chunksDone).toBeLessThan(30);
  });

  it("is idempotent when re-run after a crash between write and delete (no duplicate chunks)", async () => {
    const { store, written, staged } = fakeStore({ chunks: ["a", "b"] });
    // Simulate: chunks were written but the worker died before deleting staging rows + lease expired.
    written.set(0, { chunk_index: 0, content: "a", embedding: [1] });
    written.set(1, { chunk_index: 1, content: "b", embedding: [1] });
    const r = await processDocument(store, "doc1", { embed: okEmbed });
    expect(r).toMatchObject({ status: "indexed", chunksDone: 2 });
    expect(written.size).toBe(2); // upsert by chunk_index, not appended
    expect(staged).toHaveLength(0);
  });

  it("rejects an embedding-count mismatch instead of writing misaligned vectors", async () => {
    const { store, written } = fakeStore({ chunks: ["a", "b"] });
    const bad = vi.fn(async () => [[1]]); // 1 vector for 2 texts
    const r = await processDocument(store, "doc1", { embed: bad });
    expect(r).toMatchObject({ status: "processing", retrying: true });
    expect(written.size).toBe(0);
  });
});

describe("never indexed with chunks missing", () => {
  const minutesAgo = (ms: number) => new Date(Date.now() - ms).toISOString();

  it("called before anything is staged: waits, then finishes once the chunks arrive", async () => {
    const { store, doc, staged } = fakeStore({});
    const upload = staged.splice(0);
    expect(await processDocument(store, "doc1", { embed: okEmbed })).toMatchObject({ status: "processing", chunksDone: 0 });
    expect(doc.status).toBe("processing");
    staged.push(...upload);
    expect(await processDocument(store, "doc1", { embed: okEmbed })).toMatchObject({ status: "indexed", chunksDone: 5 });
  });

  it("catches up with a half-staged upload: embeds what is there and waits for the rest", async () => {
    const { store, doc, staged } = fakeStore({});
    const rest = staged.splice(2);
    expect(await processDocument(store, "doc1", { embed: okEmbed })).toMatchObject({ status: "processing", chunksDone: 2 });
    expect(doc.status).toBe("processing");
    staged.push(...rest);
    expect(await processDocument(store, "doc1", { embed: okEmbed })).toMatchObject({ status: "indexed", chunksDone: 5 });
  });

  it.each([0, 2])("staging that died after %i chunks ends as failed, and Retry finishes it", async (saved) => {
    const { store, doc, staged, written } = fakeStore({});
    staged.splice(saved);
    await processDocument(store, "doc1", { embed: okEmbed }); // embeds what was saved
    doc.updated_at = minutesAgo(STAGING_GRACE_MS + 1000);
    expect(await processDocument(store, "doc1", { embed: okEmbed })).toMatchObject({ status: "failed", error: INTERRUPTED_ERROR });
    expect(doc).toMatchObject({ status: "failed", error: INTERRUPTED_ERROR, chunks_done: saved });

    okEmbed.mockClear();
    expect(await processDocument(store, "doc1", { embed: okEmbed, retry: true })).toMatchObject({ status: "indexed", chunksDone: 5 });
    expect([...written.values()].sort((a, b) => a.chunk_index - b.chunk_index).map((c) => c.content)).toEqual(["a", "b", "c", "d", "e"]);
    expect(okEmbed.mock.calls.flatMap((c) => c[0])).toHaveLength(5 - saved); // stored chunks are not paid for twice
  });

  it("does not fail an old upload while another worker still holds rows", async () => {
    const { store, staged } = fakeStore({ status: "processing", updated_at: minutesAgo(STAGING_GRACE_MS * 2) });
    staged.forEach((s) => (s.claimed = true));
    expect(await processDocument(store, "doc1", { embed: okEmbed })).toMatchObject({ status: "processing" });
  });

  it("says to upload again when the missing text cannot be rebuilt", async () => {
    const { store, doc, staged, text } = fakeStore({ status: "failed", error: INTERRUPTED_ERROR });
    staged.splice(2);
    text.usable = false;
    const r = await processDocument(store, "doc1", { embed: okEmbed, retry: true });
    expect(r).toMatchObject({ status: "failed", error: UNREPAIRABLE_ERROR });
    expect(doc).toMatchObject({ status: "failed", error: UNREPAIRABLE_ERROR });
    expect(okEmbed).not.toHaveBeenCalled(); // no quota spent on a document that cannot be finished
  });

  it("a document wrongly indexed before this rule is reported as failed, and Retry finishes it", async () => {
    const { store, doc } = fakeStore({ status: "indexed" }); // rows still staged, no vectors
    expect(await processDocument(store, "doc1", { embed: okEmbed })).toMatchObject({ status: "failed", chunksDone: 0, error: INTERRUPTED_ERROR });
    expect(okEmbed).not.toHaveBeenCalled();
    expect(await processDocument(store, "doc1", { embed: okEmbed, retry: true })).toMatchObject({ status: "indexed", chunksDone: 5 });
    expect(doc).toMatchObject({ status: "indexed", chunks_done: 5 });
  });

  describe("the document is deleted while Retry is rebuilding it", () => {
    /** A failed document with most of its rows missing, plus a switch that makes it vanish. */
    function failedDocument() {
      const fake = fakeStore({ status: "failed", error: INTERRUPTED_ERROR });
      fake.staged.splice(2);
      let gone = false;
      const getDocument = fake.store.getDocument;
      fake.store.getDocument = async (id) => (gone ? null : getDocument(id));
      return { ...fake, remove: () => void ((gone = true), fake.staged.splice(0)) };
    }
    const retry = (store: IngestStore, embed: (t: string[]) => Promise<number[][]> = okEmbed) =>
      processDocument(store, "doc1", { embed, retry: true });

    it("while its text is being read back: not found, not 'part of its text was never saved'", async () => {
      const { store, remove } = failedDocument();
      store.restageMissing = async () => (remove(), false);
      expect(await retry(store)).toBeNull();
    });

    it("while rows are being staged again: not found, not a server error", async () => {
      const { store, remove } = failedDocument();
      store.restageMissing = async () => {
        remove();
        throw new Error("violates foreign key constraint");
      };
      expect(await retry(store)).toBeNull();
    });

    it("while chunks are being embedded: not found, not 'will retry'", async () => {
      const { store, remove } = failedDocument();
      store.writeChunks = async () => {
        throw new Error("new row violates row-level security policy");
      };
      expect(await retry(store, async (texts) => (remove(), okEmbed(texts)))).toBeNull();
    });

    it("still reports a real staging error for a document that exists", async () => {
      const { store } = failedDocument();
      store.restageMissing = async () => {
        throw new Error("database down");
      };
      await expect(retry(store)).rejects.toThrow("database down");
    });
  });

  it("two workers at once: one finishes, the slower one cannot undo it", async () => {
    const { store, doc, staged } = fakeStore({ chunks: Array.from({ length: 20 }, (_, i) => `t${i}`) });
    const results = await Promise.all([1, 2].map(() => processDocument(store, "doc1", { embed: okEmbed, batchSize: 3 })));
    expect(results.some((r) => r?.status === "indexed")).toBe(true);
    expect(staged).toHaveLength(0);
    // A worker whose lease expired fails late, after the document was finished.
    const late = { ...store, getDocument: async () => ({ ...doc, status: "processing" as const }), claimBatch: async () => [{ id: "x", chunk_index: 0, content: "t0", attempts: 3 }] };
    await processDocument(late, "doc1", { embed: async () => Promise.reject(new Error("late")) });
    expect(doc).toMatchObject({ status: "indexed", chunks_done: 20, error: null });
  });
});

describe("visibleStatus", () => {
  const row = { status: "indexed", chunk_count: 5, chunks_done: 5, error: null };
  it.each([
    [row, "indexed", null],
    [{ ...row, chunks_done: 0 }, "failed", INTERRUPTED_ERROR],
    [{ ...row, chunks_done: 4 }, "failed", INTERRUPTED_ERROR],
    [{ ...row, status: "processing", chunks_done: 2 }, "processing", null],
    [{ ...row, status: "failed", chunks_done: 2, error: "quota" }, "failed", "quota"],
    [{ status: null, chunk_count: null, chunks_done: null, error: null }, "indexed", null],
  ])("%j -> %s", (input, status, error) => {
    expect(visibleStatus(input)).toEqual({ status, error });
  });
});

describe("contentHash", () => {
  it("is stable for the same chunks and differs when text or order changes", () => {
    expect(contentHash(["a", "b"])).toBe(contentHash(["a", "b"]));
    expect(contentHash(["a", "b"])).not.toBe(contentHash(["b", "a"]));
    expect(contentHash(["a", "b"])).not.toBe(contentHash(["a", "c"]));
    expect(contentHash(["a"])).toMatch(/^[0-9a-f]{64}$/);
  });
});

describe("splitRawText", () => {
  it("gives back exactly the chunks the app's chunker made, blank lines in the source included", () => {
    const source = Array.from({ length: 40 }, (_, i) => `Paragraph ${i}. It has two sentences.\r\n\r\n\n\t\n- item ${i}`).join("\n\n\n");
    const chunks = chunkText(source, { chunkSize: 200, overlap: 80 }).map((c) => c.text);
    expect(chunks.length).toBeGreaterThan(5);
    expect(splitRawText(joinChunks(chunks), chunks.length)).toEqual(chunks);
  });

  it("refuses when a chunk contains the separator, or there is no text", () => {
    expect(splitRawText(joinChunks(["a\n\nb", "c"]), 2)).toBeNull();
    expect(splitRawText(null, 2)).toBeNull();
  });
});
