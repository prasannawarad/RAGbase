import { afterEach, describe, expect, it, vi } from "vitest";
import type { DocumentPage } from "@/lib/api/documents";
import { appendPage, EMPTY_LIST, listFromPage, mergeFirstPage, patchInList, removeFromList } from "@/lib/client/documentList";
import { fetchDocumentPage, fetchUnfinishedDocuments } from "@/lib/client/documents";
import type { StoredDocument } from "@/lib/client/types";

const doc = (id: string, over: Partial<StoredDocument> = {}): StoredDocument => ({
  id, name: id, preview: "", chunks: 10, chunksDone: 10, charCount: 0, wordCount: 0, avgChunkSize: 0,
  pages: null, fileType: "text", status: "indexed", error: null, uploadedAt: "", ...over,
});
const page = (ids: string, nextCursor: string | null, totals?: [number, number]): DocumentPage => ({
  documents: ids.split("").map((id) => doc(id)),
  nextCursor,
  ...(totals ? { totalDocuments: totals[0], totalChunks: totals[1] } : {}),
});
const ids = (l: { documents: { id: string }[] }) => l.documents.map((d) => d.id).join("");

/** Pages abc | def loaded, with g still on the server. */
const loaded = appendPage(listFromPage(page("abc", "c", [7, 70])), "c", page("def", "f"));

describe("paged document list", () => {
  it("keeps the server totals when more pages arrive", () => {
    expect(ids(loaded)).toBe("abcdef");
    expect(loaded).toMatchObject({ nextCursor: "f", totalDocuments: 7, totalChunks: 70 });
  });

  it("ignores a page requested before the list was cleared or reloaded", () => {
    expect(appendPage(EMPTY_LIST, "c", page("def", "f"))).toBe(EMPTY_LIST);
    expect(ids(appendPage(loaded, "c", page("def", "f")))).toBe("abcdef");
  });

  it("never lists a document twice", () => {
    expect(ids(appendPage(loaded, "f", page("fg", null)))).toBe("abcdefg");
  });

  it("refresh adds new documents on top and keeps the loaded tail and its cursor", () => {
    const next = mergeFirstPage(loaded, page("xab", "b", [8, 80]));
    expect(ids(next)).toBe("xabcdef");
    expect(next).toMatchObject({ nextCursor: "f", totalDocuments: 8, totalChunks: 80 });
  });

  it("refresh drops documents deleted elsewhere", () => {
    expect(ids(mergeFirstPage(loaded, page("acd", "d", [6, 60])))).toBe("acdef");
  });

  it("refresh starts over when the fresh page no longer overlaps, or is the whole list", () => {
    expect(mergeFirstPage(loaded, page("xyz", "z", [9, 90]))).toMatchObject({ nextCursor: "z", totalDocuments: 9 });
    expect(ids(mergeFirstPage(loaded, page("ab", null, [2, 20])))).toBe("ab");
    expect(ids(mergeFirstPage(loaded, page("", null, [0, 0])))).toBe("");
  });

  it("refresh takes the new cursor when only the first page was loaded", () => {
    const first = listFromPage(page("abc", "c", [7, 70]));
    expect(mergeFirstPage(first, page("abc", "c2", [7, 70])).nextCursor).toBe("c2");
  });

  it("removing a document adjusts the totals; an unknown id changes nothing", () => {
    expect(removeFromList(loaded, "e")).toMatchObject({ totalDocuments: 6, totalChunks: 60 });
    expect(removeFromList(loaded, "nope")).toBe(loaded);
  });

  it("patches one document", () => {
    const next = patchInList(loaded, "e", { status: "processing", chunksDone: 4 });
    expect(next.documents[4]).toMatchObject({ id: "e", chunksDone: 4 });
    expect(next.documents[3]).toBe(loaded.documents[3]);
  });
});

describe("document API client", () => {
  afterEach(() => vi.unstubAllGlobals());
  const stub = (...bodies: [number, unknown][]) => {
    const calls: string[] = [];
    vi.stubGlobal("fetch", async (url: string) => {
      calls.push(url);
      const [status, body] = bodies.shift()!;
      return new Response(typeof body === "string" ? body : JSON.stringify(body), { status });
    });
    return calls;
  };

  it("walks every page of unfinished documents", async () => {
    const calls = stub([200, page("ab", "2026-07-01T10:00:00Z_b")], [200, page("c", null)]);
    expect((await fetchUnfinishedDocuments()).map((d) => d.id)).toEqual(["a", "b", "c"]);
    expect(calls).toEqual([
      "/api/documents?status=unfinished&limit=100",
      "/api/documents?status=unfinished&limit=100&cursor=2026-07-01T10%3A00%3A00Z_b",
    ]);
  });

  it("surfaces API errors and malformed bodies as messages", async () => {
    stub([500, { error: "Request failed", code: "internal_error" }], [502, "<html>"], [200, "<html>"], [200, {}]);
    await expect(fetchDocumentPage()).rejects.toThrow("Request failed");
    await expect(fetchDocumentPage()).rejects.toThrow("Failed to load documents (502)");
    await expect(fetchDocumentPage()).rejects.toThrow("Invalid response from documents API");
    await expect(fetchDocumentPage()).rejects.toThrow("Invalid response from documents API");
  });
});
