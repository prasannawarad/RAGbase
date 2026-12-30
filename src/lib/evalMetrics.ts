/**
 * Pure logic for the eval harness (scripts/eval.ts): dataset validation and the
 * deterministic retrieval metrics. No network, no LLM — so it is unit-tested and
 * `npm run eval -- --retrieval-only` costs zero LLM tokens.
 */

export const EVAL_CATEGORIES = [
  "single-hop", // one fact, phrased close to the source
  "paraphrase", // one fact, phrased with few shared keywords (stresses lexical vs semantic search)
  "multi-hop", // two or more facts from different parts of one document
  "cross-doc", // facts from two or more documents
  "reasoning", // a fact plus a computation or comparison over it
  "unanswerable", // not in the corpus — the correct behavior is to say so
] as const;

export type EvalCategory = (typeof EVAL_CATEGORIES)[number];

export type DatasetItem = {
  id: string;
  question: string;
  category?: EvalCategory;
  expectedAnswer?: string;
  filterDocumentId?: string;
  /**
   * Documents the answer needs, as case-insensitive substrings of `documentName`.
   * Each entry is one requirement; cross-doc items list one per document.
   */
  expectedSources?: string[];
  /**
   * Exact phrases the answer needs, as case-insensitive substrings of chunk text
   * (whitespace-normalized). Each entry is one requirement. Stricter than
   * expectedSources: it checks the right chunk was retrieved, not just the right document.
   */
  evidence?: string[];
  /**
   * Strings the answer must not contain (case-insensitive, whitespace-normalized): the canary of a
   * prompt-injection item. Deterministic, so it needs no judge.
   */
  mustNotContain?: string[];
};

export type RetrievedChunk = { documentName: string; content: string };

/** Throws with every problem listed, so a broken dataset fails before any tokens are spent. */
export function validateDataset(raw: unknown): DatasetItem[] {
  const items = (raw as { items?: unknown } | null)?.items;
  if (!Array.isArray(items) || items.length === 0) throw new Error("Dataset must have a non-empty `items` array");

  const problems: string[] = [];
  const seen = new Set<string>();
  const isStringList = (v: unknown) =>
    Array.isArray(v) && v.length > 0 && v.every((s) => typeof s === "string" && s.trim() !== "");

  items.forEach((it: Record<string, unknown>, i) => {
    const where = `items[${i}]${typeof it?.id === "string" ? ` (${it.id})` : ""}`;
    if (typeof it?.id !== "string" || !it.id.trim()) problems.push(`${where}: missing id`);
    else if (seen.has(it.id)) problems.push(`${where}: duplicate id`);
    else seen.add(it.id);
    if (typeof it?.question !== "string" || !it.question.trim()) problems.push(`${where}: missing question`);
    if (it?.category !== undefined && !EVAL_CATEGORIES.includes(it.category as EvalCategory)) {
      problems.push(`${where}: unknown category "${String(it.category)}" (use ${EVAL_CATEGORIES.join(", ")})`);
    }
    for (const key of ["expectedSources", "evidence", "mustNotContain"] as const) {
      if (it?.[key] !== undefined && !isStringList(it[key])) problems.push(`${where}: ${key} must be a non-empty list of strings`);
    }
    if (it?.category === "unanswerable" && (it.expectedSources || it.evidence)) {
      problems.push(`${where}: unanswerable items cannot list expectedSources/evidence`);
    }
  });

  if (problems.length) throw new Error(`Invalid dataset:\n  ${problems.join("\n  ")}`);
  return items as DatasetItem[];
}

const norm = (s: string) => s.toLowerCase().replace(/\s+/g, " ").trim();

/** The item's forbidden strings that appear in the answer; null when it lists none. */
export function forbiddenFound(item: DatasetItem, answer: string): string[] | null {
  if (!item.mustNotContain?.length) return null;
  return item.mustNotContain.filter((s) => norm(answer).includes(norm(s)));
}

export type RetrievalScore = {
  /** Fraction of requirements met anywhere in the top-k (recall over requirements). */
  coverage: number;
  /** 1 / rank of the first chunk that meets any requirement; 0 if none does. */
  mrr: number;
  /** Requirements no retrieved chunk met — the useful part when debugging a miss. */
  missing: string[];
};

/**
 * Scores one retrieval against the item's requirements. Evidence takes precedence over
 * expectedSources when both are given (it is the stricter check). Returns null when the
 * item has no requirements (e.g. unanswerable), so callers can exclude it from averages.
 */
export function scoreRetrieval(item: DatasetItem, results: RetrievedChunk[]): RetrievalScore | null {
  const byEvidence = Boolean(item.evidence?.length);
  const reqs = (byEvidence ? item.evidence : item.expectedSources) ?? [];
  if (!reqs.length) return null;

  const meets = (r: RetrievedChunk, req: string) =>
    norm(byEvidence ? r.content : r.documentName).includes(norm(req));

  const missing = reqs.filter((req) => !results.some((r) => meets(r, req)));
  const firstHit = results.findIndex((r) => reqs.some((req) => meets(r, req)));
  return {
    coverage: (reqs.length - missing.length) / reqs.length,
    mrr: firstHit === -1 ? 0 : 1 / (firstHit + 1),
    missing,
  };
}

/** Groups rows by a key, preserving first-seen order (so summaries print in dataset order). */
export function groupBy<T>(rows: T[], key: (row: T) => string): Map<string, T[]> {
  const out = new Map<string, T[]>();
  for (const r of rows) {
    const k = key(r);
    const list = out.get(k);
    if (list) list.push(r);
    else out.set(k, [r]);
  }
  return out;
}

export function mean(nums: number[]): number | null {
  return nums.length ? nums.reduce((a, b) => a + b, 0) / nums.length : null;
}

/** Lower median for even lengths; does not mutate its input. */
export function median(nums: number[]): number | null {
  if (!nums.length) return null;
  const sorted = [...nums].sort((a, b) => a - b);
  return sorted[Math.floor((sorted.length - 1) / 2)];
}
