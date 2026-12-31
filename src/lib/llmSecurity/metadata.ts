/**
 * Checks for the JSON a model writes. Model output is untrusted input like any request body, but a bad
 * field must not cost the user the answer: each field falls back on its own, and only valid list entries
 * are kept. Used by the server (before sending) and the browser (before rendering).
 *
 * Plain checks rather than zod: this is the only validation the browser needs, and zod would add about
 * 14 kB to the page.
 */

export type AnswerMetadata = {
  confidence: "high" | "medium" | "low";
  sources_used: number[];
  key_entities: string[];
  follow_up_questions: string[];
};

export type SummaryOutput = {
  summary: string;
  topics: string[];
  key_entities: string[];
  sentiment: "positive" | "neutral" | "negative";
  complexity: "basic" | "intermediate" | "advanced";
};

const list = (value: unknown): unknown[] => (Array.isArray(value) ? value : []);

const strings = (value: unknown, maxItems: number, maxChars: number): string[] =>
  list(value)
    .filter((v): v is string => typeof v === "string" && v.trim() !== "")
    .map((v) => v.trim().slice(0, maxChars))
    .slice(0, maxItems);

function oneOf<T extends string>(value: unknown, values: readonly T[], fallback: T): T {
  const v = typeof value === "string" ? value.trim().toLowerCase() : "";
  return values.find((allowed) => allowed === v) ?? fallback;
}

function tryJson(text: string): Record<string, unknown> | null {
  try {
    const value: unknown = JSON.parse(text);
    return typeof value === "object" && value !== null ? (value as Record<string, unknown>) : {};
  } catch {
    return null;
  }
}

/** The JSON object in `text`, or an empty one. */
function parseObject(text: string): Record<string, unknown> {
  const json = text.replace(/```json|```/g, "").trim();
  // Models also put typographic spaces between tokens, where JSON allows only plain ones. Inside strings they stay.
  const spaced = () => json.replace(/"(?:[^"\\]|\\.)*"|[^\S\n]|[\u200b\u2060]/g, (m) => (m[0] === '"' ? m : " "));
  return tryJson(json) ?? tryJson(spaced()) ?? {};
}

/** The contents of an answer's `<metadata>` block; anything unusable becomes a safe default. */
export function parseAnswerMetadata(json: string): AnswerMetadata {
  const o = parseObject(json);
  const isSource = (n: unknown): n is number => Number.isInteger(n) && (n as number) > 0;
  return {
    confidence: oneOf(o.confidence, ["high", "medium", "low"], "medium"),
    sources_used: [...new Set(list(o.sources_used).filter(isSource))],
    key_entities: strings(o.key_entities, 30, 120),
    follow_up_questions: strings(o.follow_up_questions, 5, 300),
  };
}

/** Null when there is no usable summary text at all. */
/** @param clean Applied to every text the user is shown. */
export function parseSummary(raw: string, clean: (text: string) => string = (t) => t): SummaryOutput | null {
  const o = parseObject(raw);
  if (typeof o.summary !== "string" || !o.summary.trim()) return null;
  return {
    summary: clean(o.summary.trim()),
    topics: strings(o.topics, 20, 120).map(clean),
    key_entities: strings(o.key_entities, 30, 120).map(clean),
    sentiment: oneOf(o.sentiment, ["positive", "neutral", "negative"], "neutral"),
    complexity: oneOf(o.complexity, ["basic", "intermediate", "advanced"], "intermediate"),
  };
}
