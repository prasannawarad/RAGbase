/**
 * Redaction for content sent to Langfuse (prompts, questions, answers). Patterns, not a guarantee: names,
 * addresses and unusual formats pass. On by default; LANGFUSE_RAW_CONTENT=true turns it off.
 *
 * Logs have their own, stricter rule (no content at all): src/lib/logger.ts.
 * Every quantifier is bounded, because this runs over whole prompts.
 */

type Rule = [RegExp, string | ((match: string, ...groups: string[]) => string)];

const SECRETS: Rule[] = [
  [/-----BEGIN [A-Z ]{0,40}PRIVATE KEY-----[\s\S]{0,8000}?(?:-----END [A-Z ]{0,40}PRIVATE KEY-----|$)/g, "[secret]"],
  [/\beyJ[\w-]{5,4000}\.[\w-]{5,4000}(?:\.[\w-]{0,1000})?/g, "[secret]"],
  [/\b(?:gsk_|sk-|sk_live_|sk_test_|rk_live_|pk-lf-|sb_secret_|AIza|ghp_|gho_|ghs_|github_pat_|glpat-|xox[abprs]-|hf_|npm_)[\w-]{8,300}/g, "[secret]"],
  [/\b(?:AKIA|ASIA)[A-Z0-9]{16}\b/g, "[secret]"],
  [/\b(Bearer|Basic)\s+[A-Za-z0-9+/=._~-]{8,4000}/g, "$1 [secret]"],
  [/(:\/\/)[^/\s:@"']{0,200}:[^/\s@"']{1,200}@/g, "$1[secret]@"],
  [
    /\b(password|passwd|passphrase|client[_-]?secret|secret(?:[_-]?key)?|api[_-]?key|(?:access|refresh|auth)[_-]?token|private[_-]?key)(["']?\s{0,5}[:=]\s{0,5}["']?)[^\s"',;]{4,500}/gi,
    "$1$2[secret]",
  ],
  [/[\p{L}\p{N}._%+-]{1,64}@[\p{L}\p{N}.-]{1,253}\.\p{L}{2,24}/gu, "[email]"],
];

const digits = (s: string) => s.replace(/\D/g, "");

function luhn(number: string): boolean {
  let sum = 0;
  for (let i = 0; i < number.length; i++) {
    let d = Number(number[number.length - 1 - i]);
    if (i % 2) d = d * 2 > 9 ? d * 2 - 9 : d * 2;
    sum += d;
  }
  return sum % 10 === 0;
}

/** Cards can sit next to other numbers ("4111 1111 1111 1111 12 27"), so check every run of whole groups. */
function maskCards(run: string): string {
  const parts = run.split(/([ -])/); // groups at even positions, separators at odd ones
  for (let from = 0; from < parts.length; from += 2) {
    let number = "";
    for (let to = from; to < parts.length && number.length <= 19; to += 2) {
      number += parts[to];
      if (number.length >= 13 && number.length <= 19 && luhn(number)) {
        return parts.slice(0, from).join("") + "[card]" + (parts[to + 1] ?? "") + maskCards(parts.slice(to + 2).join(""));
      }
    }
  }
  return run;
}

const NUMBERS: Rule[] = [
  [/(?<![\w.])\d[\d -]{11,200}\d(?![\w])/g, maskCards],
  [/(?<![\w-])\d{3}([- ])\d{2}\1\d{4}(?![\w-])/g, "[ssn]"],
  [/(?<![\w])\+\d[\d ().-]{6,20}\d(?!\w)/g, (m) => (digits(m).length >= 8 && digits(m).length <= 15 ? "[phone]" : m)],
  [/(?<![\w.-])(?:1[ .-])?(?:\(\d{3}\) ?|\d{3}[ .-])\d{3}[ .-]\d{4}(?![\w-])/g, "[phone]"],
  [/(?<![\w.-])0\d{2,4}[ -]\d{3,4}[ -]\d{3,4}(?![\w-])/g, "[phone]"],
];

const apply = (text: string, rules: Rule[]) =>
  rules.reduce((s, [pattern, to]) => (typeof to === "string" ? s.replace(pattern, to) : s.replace(pattern, to)), text);

const UUID = /([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})/i;

export function redactText(text: string): string {
  // Chunk and document ids are needed to read a trace, and their digits can look like a card or a phone.
  return apply(text, SECRETS)
    .split(UUID)
    .map((part, i) => (i % 2 ? part : apply(part, NUMBERS)))
    .join("");
}

/** Redact every string inside a value, keeping its shape. */
export function redactContent(value: unknown, depth = 0): unknown {
  if (typeof value === "string") return redactText(value);
  if (typeof value !== "object" || value === null) return value;
  if (depth > 20) return "[truncated]";
  if (Array.isArray(value)) return value.map((v) => redactContent(v, depth + 1));
  return Object.fromEntries(Object.entries(value).map(([k, v]) => [redactText(k), redactContent(v, depth + 1)]));
}

/** Langfuse's `mask` hook: it runs on the input and output of every trace, span and generation. */
export function traceMask({ data }: { data: unknown }): unknown {
  return process.env.LANGFUSE_RAW_CONTENT?.trim().toLowerCase() === "true" ? data : redactContent(data);
}
