/**
 * Redaction for content sent to Langfuse (prompts, questions, answers). Patterns, not a guarantee: names,
 * addresses, IBANs, other countries' national phone formats and unlabelled ten-digit numbers pass.
 * On by default; LANGFUSE_RAW_CONTENT=true turns it off.
 *
 * Logs have their own, stricter rule (no content at all): src/lib/logger.ts.
 * Every quantifier is bounded, because this runs over whole prompts.
 */

type Rule = [RegExp, string | ((match: string, ...groups: string[]) => string)];

// PDFs and models write other hyphens and spaces than ASCII ones ("555‑123‑4567" with U+2011).
const HYPHENS = "\\u2010-\\u2015\\u2212-";
const SPACES = " \\u00a0\\u2000-\\u200a\\u202f";
const S = `[${SPACES}]`;
const SEP = `[${SPACES}${HYPHENS}]`;
const re = (source: string, flags = "g") => new RegExp(source, flags);

// ---------------------------------------------------------------- secrets

const B64 = "[A-Za-z0-9+/=]";
const EOL = "(?:\\s|\\\\[nr])";
const PEM = (edge: "BEGIN" | "END") => `-----${edge} [A-Z ]{0,40}PRIVATE KEY-----`;

/**
 * A private key can be cut into chunks that arrive separately and in any order, so its pieces are found on
 * their own: whole, from BEGIN on, full lines from the middle, and the last line before END. Only key text goes.
 */
const PRIVATE_KEYS: Rule[] = [
  [re(`${PEM("BEGIN")}(?:(?!-----BEGIN)[\\s\\S]){0,20000}?${PEM("END")}`), "[secret]"],
  [
    re(`${PEM("BEGIN")}(?:${EOL}|(?:Proc-Type|DEK-Info): ?[^\\n]{0,100}|${B64}{16,200}){0,20000}(?:${B64}{1,15}(?=\\s{0,9}(?:<|$)))?`),
    "[secret]\n",
  ],
  [
    re(`(?<!${B64})(?:${B64}{1,59}${EOL}{1,4})?(?:${B64}{60,76}${EOL}{1,4}){2,}${B64}{0,76}`),
    // Lists of SHA-256 hashes have the same shape, but only hex digits.
    (m) => (m.split(/\s|\\[nr]/).some((line) => line.length >= 60 && /[g-zG-Z+/]/.test(line)) ? "[secret]\n" : m),
  ],
  [re(`(?<!${B64})(?:${B64}{1,80}\\s{1,4}){0,2}${PEM("END")}`), "[secret]"],
];

const SECRET_NAME = /(?:(?:password|passwd|passphrase|pwd|secret)s?|(?:api|access|secret|private|service|role|anon|auth|encryption|signing|master)[_-]?key|(?:access|refresh|auth)[_-]?token)$/i;
/** Names that are often harmless (`max_tokens: 3000`), so the value has to look like a secret too. */
const MAYBE_SECRET_NAME = /(?:(?:^|[_-])[Tt]oken|_TOKEN|^TOKEN|[a-z0-9]Token|^[A-Z0-9_]+_KEY)$/;
const NOT_A_SECRET =
  /^(?:required|optional|mandatory|needed|string|text|null|undefined|none|true|false|missing|invalid|incorrect|expired|wrong|unset|empty|hidden|changed|reset|must|should|shall|may|can|cannot|will|is|are|was|has|the|this|that|your|our|its|not|for|with|\[secret|process\.env.*|\$.*)$/i;

const PROSE_AFTER_SECRET = /^(?:ingredients?|recipes?|sauces?|formulas?|weapons?|agents?|services?|ballots?|santa|society)$/i;

function maskAssignment(whole: string, name: string, equals: string, value: string): string {
  const [, open, inner, close] = value.match(/^(["']?)([\s\S]*?)(\\*["']?)$/)!;
  const bare = inner!.replace(/[.)\]}>]+$/, "");
  // "Secret: ingredient" and "secret: swordfish" have the same shape, so only words that commonly follow "secret" pass.
  const prose = /^secrets?$/i.test(name) && /:\s/.test(equals) && !open && PROSE_AFTER_SECRET.test(bare);
  const secret = SECRET_NAME.test(name)
    ? !prose && !NOT_A_SECRET.test(bare)
    : MAYBE_SECRET_NAME.test(name) && bare.length >= 8 && /\d/.test(bare) && /[a-z]/i.test(bare);
  return secret ? `${name}${equals}${open}[secret]${close}` : whole;
}

const SECRETS: Rule[] = [
  ...PRIVATE_KEYS,
  [/(?<![\w-])eyJ[\w-]{5,4000}\.[\w-]{5,4000}(?:\.[\w-]{0,1000})?/g, "[secret]"],
  [/\b(?:gsk_|sk-|sk_live_|sk_test_|rk_live_|pk-lf-|sb_secret_|sbp_|whsec_|AIza|ghp_|gho_|ghs_|github_pat_|glpat-|xox[abprs]-|hf_|npm_)[\w-]{8,300}/g, "[secret]"],
  [/\b(?:AKIA|ASIA)[A-Z0-9]{16}\b/g, "[secret]"],
  // "Basic information" is prose: a credential has a digit, a symbol or capitals inside.
  [
    /\b(Bearer|Basic)(\s+)([A-Za-z0-9+/=._~-]{8,4000})/g,
    (m, scheme, gap, value) => (/[\d+/=]|[a-z][A-Z]/.test(value!) ? `${scheme}${gap}[secret]` : m),
  ],
  [/(authorization["']?\s{0,3}[:=]\s{0,3}["']?(?:bearer|basic|token)\s+)[A-Za-z0-9+/=._~-]{8,4000}/gi, "$1[secret]"],
  [/(:\/\/)[^/\s:@"']{0,200}:[^/\s@"']{1,200}@/g, "$1[secret]@"],
  // `name = value`, `"name": "value"`, and the same inside a JSON string (`\"name\":\"value\"`).
  [
    /(?<![\w-])([\w-]{1,200})(\\{0,4}["']?\s{0,5}[:=]\s{0,5}\\{0,4})("[^"\n]{4,500}"|'[^'\n]{4,500}'|["']?(?:[^\s"',;\\]|\\(?!["'\\])){4,500})/g,
    maskAssignment,
  ],
  [/[\p{L}\p{N}._%+\u2010\u2011-]{1,64}@[\p{L}\p{N}.\u2010\u2011-]{1,253}\.\p{L}{2,24}/gu, "[email]"],
];

// ---------------------------------------------------------------- numbers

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

/** Number ranges of Visa, Mastercard, Amex, Diners, JCB, Discover and UnionPay, by length. */
const isCard = (n: string) =>
  (n.length === 14 ? /^3[068]/ : n.length === 15 ? /^3[47]/ : /^(?:4|5[1-5]|2[2-7]|35|6(?:011|2|4[4-9]|5))/).test(n) && luhn(n);
const CARD_SHAPES = ["4,4,4,4", "4,4,4,4,3", "4,6,5", "4,6,4", "8,8"];

/**
 * Cards can sit next to other numbers ("4111 1111 1111 1111 12 27"), so every run of whole groups is checked.
 * In a longer row of four-digit numbers only every fourth start (and the last) counts: a table is not a card.
 */
function maskCards(run: string): string {
  const parts = run.split(re(`(${SEP})`)); // groups at even positions, separators at odd ones
  const groups = parts.filter((_, i) => i % 2 === 0);
  const fours = (from: number, step: 1 | -1) => {
    let n = 0;
    while (groups[from + n * step]?.length === 4) n++;
    return n;
  };
  let out = "";
  for (let from = 0; from < groups.length; from++) {
    const size = [1, 2, 3, 5, 4].find((n) => {
      const taken = groups.slice(from, from + n);
      const number = taken.join("");
      if (taken.length < n || number.length < 13 || number.length > 19 || !isCard(number)) return false;
      if (n === 1) return true;
      if (!CARD_SHAPES.includes(taken.map((g) => g.length).join())) return false;
      return n < 4 || (fours(from, -1) - 1) % 4 === 0 || fours(from, 1) === 4;
    });
    out += size ? "[card]" : groups[from];
    if (size) from += size - 1;
    out += parts[from * 2 + 1] ?? "";
  }
  return out;
}

const phone = (min: number, max: number) => (m: string) => {
  const n = digits(m).length;
  // "0900 20240115" is a time and a date.
  return n >= min && n <= max && !/(?<!\d)(?:19|20)\d\d(?:0[1-9]|1[0-2])[0-3]\d$/.test(m) ? "[phone]" : m;
};
const START = "(?<![\\w.-])";
const END = "(?![\\w-]|\\.\\d)";
/** "SKU 98765-43210" is not a phone number. */
const NOT_LABELLED = "(?<!(?<![A-Za-z])(?:sku|part|item|serial|batch|lot|ref|invoice|po|art|model|ticket)(?:\\s?(?:no|nr|number))?\\.?[\\s:#]{0,3})";

/** National formats covered: US, UK, France, Germany, India, Brazil; any country with a leading `+`. */
const NUMBERS: Rule[] = [
  [re(`(?<![\\w.])\\d[\\d${SPACES}${HYPHENS}]{11,200}\\d(?!\\w)`), maskCards],
  [re(`(?<![\\w-])\\d{3}(${SEP})\\d{2}\\1\\d{4}(?![\\w-])`), "[ssn]"],
  [re(`(?<!\\w)\\+\\d[\\d().\\/${SPACES}${HYPHENS}]{6,20}\\d(?!\\w)`), phone(8, 15)],
  [re(`${START}00(?:1|[34]\\d|55|61|91)(?:${S}?\\(0\\))?(?:[.${SPACES}${HYPHENS}]?\\d{1,11}){1,6}${END}`), phone(11, 16)],
  [re(`${START}(?:1[.${SPACES}${HYPHENS}])?(?:\\(\\d{3}\\)${S}?|\\d{3}[.${SPACES}${HYPHENS}])\\d{3}[.${SPACES}${HYPHENS}]\\d{4}(?![\\w-])`), "[phone]"],
  // 06 12 34 56 78
  [re(`${START}0[1-9]([.${SPACES}${HYPHENS}])\\d{2}(?:\\1\\d{2}){3}(?!\\1?\\d)${END}`), "[phone]"],
  // 07911 123456, 020 7946 0958, 0171/1234567, 0171 12 34 567
  [re(`${NOT_LABELLED}${START}0[1-9]\\d{1,3}(?:${S}?\\/${S}?|${SEP})\\d{2,8}(?:${SEP}\\d{2,4}){0,3}${END}`, "gi"), phone(9, 12)],
  [re(`${NOT_LABELLED}${START}\\(0\\d{2,4}\\)${S}?\\d{3,8}(?:${SEP}\\d{3,4}){0,2}${END}`, "gi"), phone(9, 12)],
  // 98765 43210, unless it is part of a row of numbers
  [re(`(?<!\\d${S})${NOT_LABELLED}${START}0?[6-9]\\d{4}${SEP}\\d{5}(?!${S}\\d)${END}`, "gi"), "[phone]"],
  [re(`${NOT_LABELLED}${START}\\(\\d{2}\\)${S}?9?\\d{4}${SEP}\\d{4}${END}`, "gi"), "[phone]"],
  // Ten plain digits are more often an id, so they need a word that says otherwise.
  [
    /(?<!\p{L})(t[eé]l(?:[eé]phone|efon)?|phone|mobile?|cell|fax|whatsapp|handy|portable)((?:\s?(?:no|nr|number))?\.?[\s:=#]{0,4})\d{9,12}(?!\w)/giu,
    "$1$2[phone]",
  ],
];

const apply = (text: string, rules: Rule[]) =>
  rules.reduce((s, [pattern, to]) => (typeof to === "string" ? s.replace(pattern, to) : s.replace(pattern, to)), text);

const UUID = /([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})/i;

export function redactText(text: string): string {
  // Chunk and document ids are needed to read a trace, and their digits can look like a card or a phone.
  // Zero-width characters inside a number are invisible, and would hide it from every rule.
  return apply(text.replace(/(?<=\d)[\u200b-\u200d\u2060\ufeff\u00ad]+(?=\d)/g, ""), SECRETS)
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
