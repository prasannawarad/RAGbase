/**
 * Output check for generated answers, usable on a stream. It removes citations of sources the model was
 * never given, writes the bracket styles models use (`【Source 1】`, `【1†L3-L5】`) as the `[Source N]` the UI
 * links, and replaces the metadata block with one that passed the schema (or removes a half-written one;
 * the client then uses its defaults). All other text passes through unchanged.
 *
 * Text is held back only while it could still turn out to be a citation or the start of the block.
 */
import { parseAnswerMetadata } from "./metadata";

const OPEN = "<metadata>";
const CLOSE = "</metadata>";
/** Clients hide everything from the exact tag on, so a tag that is only being talked about is sent like this. */
const MENTION = "<metadata >";

const SPACE = "[ \\t\u00a0\u202f]";
const OPENERS = "[(【［（";
/** Any bracketed text without a bracket inside; parseCitation decides whether it is a citation. */
const BRACKETED = new RegExp(
  `(${SPACE}{0,8})(${["[]", "()", "【】", "［］", "（）"].map(([a, b]) => `\\${a}[^[\\]()【】［］（）]*\\${b}`).join("|")})`,
  "g"
);
/** What a citation may hold besides its first word: numbers, joiners and labels. */
const PARTS = "(?:[\\s\\d,;:&#./\u2010-\u2015-]|and|or|sources?|chunks?|nos?|numbers?)*";
const WHOLE = { named: new RegExp(`^\\s*sources?${PARTS}$`, "i"), bare: new RegExp(`^${PARTS}$`, "i") };
const PARTIAL = { named: new RegExp(`^\\s*sources?${PARTS}[a-z]{0,6}$`, "i"), bare: new RegExp(`^${PARTS}[a-z]{0,6}$`, "i") };
const MAX_LENGTH = 1000;

/** 【】 is what models write for citations, so a bare number counts there; `[1]` and `(1)` may be footnotes. */
const kindOf = (bracket: string) => (bracket === "【" ? "bare" : "named");
/** Same width for every spelling, without the line reference in `1†L3-L5`. Null: too long to be a citation. */
function plain(body: string): string | null {
  const text = body.normalize("NFKC").replace(/\s+/g, " ");
  return text.length > MAX_LENGTH ? null : text.replace(/†[^,;†]*/g, "");
}

/** The source ranges a bracket cites, or null when it is ordinary text. */
function parseCitation(bracketed: string): [number, number][] | null {
  const body = plain(bracketed.slice(1, -1));
  if (body === null || !WHOLE[kindOf(bracketed[0]!)].test(body)) return null;
  const numbers = body
    .replace(/chunks?[\s#]*\d+(?:\s*[\u2010-\u2015-]\s*\d+)?/gi, "") // "Source 1, chunk 9"
    .replace(/([:,]\s*|^\s*)(?:19|20)\d\d(?!\d)/g, "$1"); // "Source: 2023"
  const ranges = [...numbers.matchAll(/(\d+)(?:[.:]\d+)?(?:\s*[\u2010-\u2015-]\s*(\d+))?/g)].map((m): [number, number] => {
    const a = Number(m[1]);
    const b = m[2] === undefined ? a : Number(m[2]);
    return [Math.min(a, b), Math.max(a, b)];
  });
  return ranges.length ? ranges : null;
}

/** Index from which `buf` must wait for more input. */
function holdFrom(buf: string): number {
  let from = buf.length;
  const bracket = Math.max(...[...OPENERS].map((c) => buf.lastIndexOf(c)));
  if (bracket >= 0) {
    const tail = plain(buf.slice(bracket + 1));
    if (tail !== null && ("sources".startsWith(tail.trim().toLowerCase()) || PARTIAL[kindOf(buf[bracket]!)].test(tail))) from = bracket;
  }
  const angle = buf.lastIndexOf("<");
  if (angle >= 0 && angle < from && OPEN.startsWith(buf.slice(angle))) from = angle;
  // Spaces before a dropped citation go with it.
  while (from > 0 && /[ \t\u00a0\u202f]/.test(buf[from - 1]!)) from--;
  return from;
}

const OUR_KEYS = /"(?:confidence|sources_used|key_entities|follow_up_questions)"/;

/**
 * Split what follows the first `<metadata>{` into text, the answer's real block and the rest. The real one is
 * the last that has our fields; earlier ones the answer was quoting stay as text.
 */
function splitMetadata(rest: string): { before: string; json: string | null; after: string } {
  const segments = rest.split(OPEN).slice(1).map((text) => {
    const end = text.indexOf(CLOSE);
    return { text, json: end < 0 ? null : text.slice(0, end), after: end < 0 ? "" : text.slice(end + CLOSE.length) };
  });
  const lastWhere = (test: (json: string) => boolean) => segments.reduce((found, s, i) => (s.json !== null && test(s.json) ? i : found), -1);
  const ours = lastWhere((json) => OUR_KEYS.test(json));
  const block = ours >= 0 ? ours : lastWhere(() => true);
  // Without a block, the last tag is one that was cut off: everything from there on goes.
  const end = block >= 0 ? block : segments.length - 1;
  const before = segments
    .slice(0, end)
    .map((s) => (s.json !== null && OUR_KEYS.test(s.json) ? s.after : MENTION + s.text))
    .join("");
  if (block < 0) return { before, json: null, after: "" };
  return { before, json: segments[block]!.json, after: segments.slice(block).map((s) => s.after).join("") };
}

export function createAnswerFilter(allowedSources: Iterable<number>) {
  const allowed = new Set(allowedSources);
  let buf = "";
  let inMetadata = false;
  let droppedCitations = 0;
  let last = ""; // last character already passed on

  const checkCitations = (text: string) => {
    const out = text.replace(BRACKETED, (whole: string, space: string, bracketed: string, at: number) => {
      // `cfg[source 5]` is code. Models capitalise the word, or put a space before the bracket.
      if (!space && /^\[\s*source/.test(bracketed) && /\w/.test(at ? text[at - 1]! : last)) return whole;
      const ranges = parseCitation(bracketed);
      if (!ranges) return whole;
      const kept = new Set<number>();
      let bad = 0;
      for (const [first, end] of ranges) {
        const valid = [...allowed].filter((n) => n >= first && n <= end);
        valid.forEach((n) => kept.add(n));
        if (valid.length !== end - first + 1) bad++;
      }
      droppedCitations += bad;
      if (!bad && !/^[【［]/.test(bracketed)) return whole;
      return kept.size ? space + [...kept].map((n) => `[Source ${n}]`).join(" ") : "";
    });
    last = text.slice(-1) || last;
    return out;
  };

  return {
    push(text: string): string {
      buf += text;
      let out = "";
      while (!inMetadata) {
        const open = buf.indexOf(OPEN);
        const cut = open >= 0 ? open : holdFrom(buf);
        out += checkCitations(buf.slice(0, cut));
        buf = buf.slice(cut);
        if (open < 0) break;
        const next = buf.slice(OPEN.length);
        if (/^\s*(?:\{|```)/.test(next)) inMetadata = true;
        else if (/^\s*`{0,2}$/.test(next)) break; // can't tell yet
        else {
          out += checkCitations(MENTION);
          buf = next;
        }
      }
      return out;
    },
    end(): string {
      const rest = buf;
      buf = "";
      if (!inMetadata) return rest.startsWith(OPEN) ? "" : checkCitations(rest);
      const { before, json, after } = splitMetadata(rest);
      if (json === null) return checkCitations(before);
      const metadata = parseAnswerMetadata(json);
      metadata.sources_used = metadata.sources_used.filter((n) => allowed.has(n));
      return `${checkCitations(before)}${OPEN}${JSON.stringify(metadata)}${CLOSE}${checkCitations(after)}`;
    },
    get droppedCitations() {
      return droppedCitations;
    },
  };
}
export type AnswerFilter = ReturnType<typeof createAnswerFilter>;

/** Run a UTF-8 text stream through a filter. Errors and cancellation pass through to the other side. */
export function filterTextStream(source: ReadableStream<Uint8Array>, filter: AnswerFilter): ReadableStream<Uint8Array> {
  const reader = source.getReader();
  const decoder = new TextDecoder();
  const encoder = new TextEncoder();
  return new ReadableStream<Uint8Array>({
    async pull(controller) {
      // pull() is not called again until something is enqueued, so read on while text is held back.
      for (;;) {
        const { done, value } = await reader.read();
        const text = done ? filter.push(decoder.decode()) + filter.end() : filter.push(decoder.decode(value, { stream: true }));
        if (text) controller.enqueue(encoder.encode(text));
        if (done) return controller.close();
        if (text) return;
      }
    },
    cancel(reason) {
      return reader.cancel(reason);
    },
  });
}
