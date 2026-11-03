import { describe, expect, it } from "vitest";
import { groupBy, mean, median, scoreRetrieval, validateDataset, type DatasetItem } from "@/lib/evalMetrics";

const chunk = (documentName: string, content = "") => ({ documentName, content });

describe("validateDataset", () => {
  it("accepts a minimal valid dataset", () => {
    expect(validateDataset({ items: [{ id: "a", question: "q?" }] })).toHaveLength(1);
  });

  it.each([null, {}, { items: [] }, { items: "x" }])("rejects a missing or empty items array: %j", (raw) => {
    expect(() => validateDataset(raw)).toThrow(/non-empty `items`/);
  });

  it("reports every problem at once, not just the first", () => {
    const run = () =>
      validateDataset({
        items: [
          { id: "a", question: "q" },
          { id: "a", question: "q" },
          { question: "q" },
          { id: "b", question: "  " },
          { id: "c", question: "q", category: "trivia" },
          { id: "d", question: "q", expectedSources: [] },
          { id: "e", question: "q", evidence: ["ok", 3] },
          { id: "f", question: "q", category: "unanswerable", expectedSources: ["x"] },
        ],
      });
    expect(run).toThrow(/duplicate id/);
    expect(run).toThrow(/items\[2\]: missing id/);
    expect(run).toThrow(/\(b\): missing question/);
    expect(run).toThrow(/unknown category "trivia"/);
    expect(run).toThrow(/\(d\): expectedSources must be/);
    expect(run).toThrow(/\(e\): evidence must be/);
    expect(run).toThrow(/\(f\): unanswerable items cannot/);
  });
});

describe("scoreRetrieval", () => {
  const results = [
    chunk("IT_KB.csv", "Back up files at least once a week."),
    chunk("Premier Consulting Analysis.pdf", "Projects over 400 function points escalate to the CIO."),
    chunk("Visualization Rhetoric.pdf", "Jessica   Hullman and Nicholas Diakopoulos"),
  ];

  it("returns null when the item has no requirements (unanswerable/legacy items)", () => {
    expect(scoreRetrieval({ id: "u", question: "q" }, results)).toBeNull();
  });

  it("matches document names case-insensitively and reports rank via MRR", () => {
    const s = scoreRetrieval({ id: "p", question: "q", expectedSources: ["premier"] }, results);
    expect(s).toEqual({ coverage: 1, mrr: 0.5, missing: [] });
  });

  it("gives partial coverage when only some documents of a cross-doc item are retrieved", () => {
    const s = scoreRetrieval({ id: "x", question: "q", expectedSources: ["premier", "turnitin"] }, results);
    expect(s?.coverage).toBe(0.5);
    expect(s?.missing).toEqual(["turnitin"]);
    expect(s?.mrr).toBe(0.5);
  });

  it("scores zero with an empty result list", () => {
    expect(scoreRetrieval({ id: "p", question: "q", expectedSources: ["premier"] }, [])).toEqual({
      coverage: 0,
      mrr: 0,
      missing: ["premier"],
    });
  });

  it("normalizes whitespace and case when matching evidence in chunk text", () => {
    const s = scoreRetrieval({ id: "v", question: "q", evidence: ["jessica hullman"] }, results);
    expect(s).toEqual({ coverage: 1, mrr: 1 / 3, missing: [] });
  });

  it("prefers the stricter evidence check over expectedSources when both are set", () => {
    const item: DatasetItem = { id: "p", question: "q", expectedSources: ["premier"], evidence: ["VP of Finance"] };
    expect(scoreRetrieval(item, results)).toEqual({ coverage: 0, mrr: 0, missing: ["VP of Finance"] });
  });

  it("does not match evidence against document names, or sources against chunk text", () => {
    expect(scoreRetrieval({ id: "a", question: "q", evidence: ["premier"] }, results)?.coverage).toBe(0);
    expect(scoreRetrieval({ id: "b", question: "q", expectedSources: ["once a week"] }, results)?.coverage).toBe(0);
  });
});

describe("aggregation helpers", () => {
  it("mean and median return null for no data instead of a misleading 0", () => {
    expect(mean([])).toBeNull();
    expect(median([])).toBeNull();
  });

  it("median uses the lower middle for even lengths and does not mutate input", () => {
    const xs = [40, 10, 30, 20];
    expect(median(xs)).toBe(20);
    expect(median([5])).toBe(5);
    expect(xs).toEqual([40, 10, 30, 20]);
  });

  it("groupBy preserves first-seen key order", () => {
    const g = groupBy([{ k: "b" }, { k: "a" }, { k: "b" }], (r) => r.k);
    expect([...g.keys()]).toEqual(["b", "a"]);
    expect(g.get("b")).toHaveLength(2);
  });
});
