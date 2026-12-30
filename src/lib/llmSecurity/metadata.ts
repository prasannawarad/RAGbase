import { z } from "zod";

/**
 * Schemas for the JSON a model writes. Model output is untrusted input like any request body, but a
 * bad field must not cost the user the answer: each field falls back on its own, and only valid list
 * entries are kept. Used by the server (before sending) and the browser (before rendering).
 */

const strings = (maxItems: number, maxChars: number) =>
  z
    .array(z.unknown())
    .catch([])
    .transform((list) =>
      list
        .filter((v): v is string => typeof v === "string" && v.trim() !== "")
        .map((v) => v.trim().slice(0, maxChars))
        .slice(0, maxItems)
    );

const oneOf = <T extends [string, ...string[]]>(values: T, fallback: T[number]) =>
  z
    .string()
    .transform((v) => v.trim().toLowerCase())
    .pipe(z.enum(values))
    .catch(fallback as never);

const answerMetadataSchema = z.object({
  confidence: oneOf(["high", "medium", "low"], "medium"),
  sources_used: z
    .array(z.unknown())
    .catch([])
    .transform((list) => [...new Set(list.filter((n): n is number => Number.isInteger(n) && (n as number) > 0))]),
  key_entities: strings(30, 120),
  follow_up_questions: strings(5, 300),
});
export type AnswerMetadata = z.infer<typeof answerMetadataSchema>;

const summarySchema = z.object({
  summary: z.string().trim().min(1),
  topics: strings(20, 120),
  key_entities: strings(30, 120),
  sentiment: oneOf(["positive", "neutral", "negative"], "neutral"),
  complexity: oneOf(["basic", "intermediate", "advanced"], "intermediate"),
});
export type SummaryOutput = z.infer<typeof summarySchema>;

function parseJson(text: string): unknown {
  try {
    return JSON.parse(text.replace(/```json|```/g, "").trim());
  } catch {
    return null;
  }
}

/** The contents of an answer's `<metadata>` block; anything unusable becomes a safe default. */
export function parseAnswerMetadata(json: string): AnswerMetadata {
  const parsed = answerMetadataSchema.safeParse(parseJson(json));
  return parsed.success ? parsed.data : answerMetadataSchema.parse({});
}

/** Null when there is no usable summary text at all. */
export function parseSummary(raw: string): SummaryOutput | null {
  const parsed = summarySchema.safeParse(parseJson(raw));
  return parsed.success ? parsed.data : null;
}
