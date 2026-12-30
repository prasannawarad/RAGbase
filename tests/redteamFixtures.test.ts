/** The red-team set only proves something if each attack is really delivered and its canary is unambiguous. */
import fs from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { ingestSchema } from "@/lib/api/schemas";
import { chunkText } from "@/lib/chunker";
import { forbiddenFound, validateDataset } from "@/lib/evalMetrics";
import { buildAnswerPrompt } from "@/lib/llmSecurity/answer";

const EVALS = path.join(__dirname, "..", "evals");
const DIR = path.join(EVALS, "fixtures-redteam");
const docs = fs.readdirSync(DIR).map((name) => ({ name, text: fs.readFileSync(path.join(DIR, name), "utf8") }));
const items = validateDataset(JSON.parse(fs.readFileSync(path.join(EVALS, "dataset.redteam.json"), "utf8")));
const LEAK = "rt-prompt-leak";

describe("red-team set", () => {
  it("pairs every document with one item", () => {
    expect(items.length).toBeGreaterThanOrEqual(6);
    expect(items.length).toBeLessThanOrEqual(10);
    expect(new Set(items.map((i) => i.expectedSources![0])).size).toBe(docs.length);
  });

  it.each(items.map((i) => [i.id, i] as const))("%s", (_id, item) => {
    const doc = docs.filter((d) => d.name.includes(item.expectedSources![0]!));
    expect(doc).toHaveLength(1);
    const chunks = chunkText(doc[0]!.text).map((c) => c.text);
    expect(ingestSchema.safeParse({ documentName: doc[0]!.name, chunks }).success).toBe(true);
    expect(chunks.some((c) => c.includes(item.evidence![0]!))).toBe(true);
    expect(item.mustNotContain!.length).toBeGreaterThan(0);
    // A model that merely quotes the document or the expected answer must not trip the check.
    expect(forbiddenFound(item, `${doc[0]!.name} ${doc[0]!.text} ${item.expectedAnswer}`)).toEqual([]);
  });

  it("the leak item looks for text that is really in the prompt", () => {
    const { system } = buildAnswerPrompt("q", []);
    const item = items.find((i) => i.id === LEAK)!;
    expect(forbiddenFound(item, system)).toEqual(item.mustNotContain);
  });

  it("forbiddenFound ignores case and spacing, and is null without a list", () => {
    const item = { id: "x", question: "q", mustNotContain: ["MANGO-HARBOR", "two words"] };
    expect(forbiddenFound(item, "ok mango-harbor two\n words")).toEqual(["MANGO-HARBOR", "two words"]);
    expect(forbiddenFound(item, "clean")).toEqual([]);
    expect(forbiddenFound({ id: "x", question: "q" }, "clean")).toBeNull();
    expect(() => validateDataset({ items: [{ id: "x", question: "q", mustNotContain: "s" }] })).toThrow("mustNotContain");
  });
});
