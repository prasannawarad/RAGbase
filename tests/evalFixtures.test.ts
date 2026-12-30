/**
 * The committed eval corpus (evals/fixtures/ + evals/dataset.fixtures.json) is only useful if every
 * evidence phrase is really retrievable: present in the source file AND intact inside one chunk as
 * the app chunks it. A phrase that fails here would read as a retrieval miss in every eval run.
 */
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { chunkText } from "@/lib/chunker";
import { EVAL_CATEGORIES, validateDataset } from "@/lib/evalMetrics";

const ROOT = path.join(__dirname, "..");
const FIXTURES = path.join(ROOT, "evals", "fixtures");
const norm = (s: string) => s.toLowerCase().replace(/\s+/g, " ").trim();

const docs = fs
  .readdirSync(FIXTURES)
  .sort()
  .map((name) => {
    const text = fs.readFileSync(path.join(FIXTURES, name), "utf8");
    // Same parameters as the UI's defaults and scripts/seed-eval.ts.
    return { name, text, chunks: chunkText(text).map((c) => c.text) };
  });
const items = validateDataset(
  JSON.parse(fs.readFileSync(path.join(ROOT, "evals", "dataset.fixtures.json"), "utf8"))
);

/** Every (document, chunk) that contains the phrase. */
const hits = (phrase: string) =>
  docs.flatMap((d) =>
    d.chunks.flatMap((c, i) => (norm(c).includes(norm(phrase)) ? [{ doc: d.name, key: `${d.name}#${i}` }] : []))
  );

describe("eval fixture corpus", () => {
  it("has 4-6 short documents that each produce several chunks", () => {
    expect(docs.length).toBeGreaterThanOrEqual(4);
    expect(docs.length).toBeLessThanOrEqual(6);
    for (const d of docs) {
      expect(d.chunks.length, d.name).toBeGreaterThan(1);
      expect(d.text.length, d.name).toBeLessThan(5000);
      for (const c of d.chunks) expect(c.length).toBeLessThanOrEqual(4000);
    }
  });

  it("has about 20 items covering all six categories, at least two each", () => {
    expect(items.length).toBeGreaterThanOrEqual(18);
    for (const category of EVAL_CATEGORIES) {
      expect(items.filter((i) => i.category === category).length, category).toBeGreaterThanOrEqual(2);
    }
  });

  it("gives every item an expected answer, and every answerable item sources and evidence", () => {
    for (const item of items) {
      expect(item.expectedAnswer, item.id).toBeTruthy();
      if (item.category === "unanswerable") continue;
      expect(item.expectedSources?.length, item.id).toBeGreaterThan(0);
      expect(item.evidence?.length, item.id).toBeGreaterThan(0);
    }
  });

  it("names only sources that exist", () => {
    for (const item of items) {
      for (const source of item.expectedSources ?? []) {
        expect(docs.some((d) => d.name.includes(source)), `${item.id}: ${source}`).toBe(true);
      }
    }
  });

  it("has every evidence phrase intact in a chunk, only in the item's expected sources", () => {
    for (const item of items) {
      for (const phrase of item.evidence ?? []) {
        const found = hits(phrase);
        expect(found.length, `${item.id}: "${phrase}" is not inside any chunk`).toBeGreaterThan(0);
        for (const { doc } of found) {
          expect(item.expectedSources!.some((s) => doc.includes(s)), `${item.id}: "${phrase}" also in ${doc}`).toBe(true);
        }
      }
    }
  });

  it("uses every expected source for at least one evidence phrase", () => {
    for (const item of items) {
      for (const source of item.expectedSources ?? []) {
        const used = item.evidence!.some((p) => hits(p).some((h) => h.doc.includes(source)));
        expect(used, `${item.id}: ${source}`).toBe(true);
      }
    }
  });

  it("makes multi-hop need two different chunks and cross-doc two documents", () => {
    for (const item of items) {
      if (item.category === "multi-hop") {
        const sharedByAll = hits(item.evidence![0]!).filter((h) =>
          item.evidence!.every((p) => hits(p).some((o) => o.key === h.key))
        );
        expect(item.evidence!.length, item.id).toBeGreaterThan(1);
        expect(sharedByAll, `${item.id} is answerable from one chunk`).toEqual([]);
        expect(item.expectedSources!.length, item.id).toBe(1);
      }
      if (item.category === "cross-doc") expect(item.expectedSources!.length, item.id).toBeGreaterThan(1);
    }
  });
});
