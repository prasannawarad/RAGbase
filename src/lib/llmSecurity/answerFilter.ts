/**
 * Output check for generated answers, usable on a stream. It does not depend on the model behaving:
 * - citations of sources the model was never given are removed, and the bracket styles models use
 *   (`【Source 1】`, `【1†L3-L5】`) are written as the `[Source N]` the UI links;
 * - images are removed, and so is every address that is not, exactly, in the sources or the question. A link
 *   keeps its label. This stops an injected instruction from sending data out in a URL;
 * - the metadata block is replaced with one that passed the schema (or removed when half-written; the client
 *   then uses its defaults).
 * Code keeps its `![0](y)` and `![i][j]`, but an address in it is checked like any other.
 * All other text passes through unchanged. Text is held back only while it could still become one of these.
 */
import { LIMITS } from "@/lib/api/schemas";
import type { AnswerSource } from "./answer";
import { FULL_URL, GLUED_URL, HOST, isUrlChar, looksLikeTarget, SCHEMES, splitTrailing, TAIL, urlsIn, visible, WORD_CHAR, type AllowedUrls } from "./links";
import { parseAnswerMetadata, type AnswerMetadata } from "./metadata";

const OPEN = "<metadata>";
const CLOSE = "</metadata>";
/** Clients hide everything from the exact tag on, so a tag that is only being talked about is sent like this. */
const MENTION = "<metadata >";
export const REMOVED_LINK = "[link removed]";

// ---------------------------------------------------------------- citations

const PAIRS: Record<string, string> = { "[": "]", "(": ")", "【": "】", "［": "］", "（": "）" };
const NOT_BRACKET = "[^[\\]()【】［］（）]*";
/** What a citation may hold besides its first word: numbers, joiners and labels. */
const PARTS = "(?:[\\s\\d,;:&#./\u2010-\u2015-]|and|or|sources?|chunks?|nos?|numbers?)*";
const WHOLE = { named: new RegExp(`^\\s*sources?${PARTS}$`, "i"), bare: new RegExp(`^${PARTS}$`, "i") };
const PARTIAL = { named: new RegExp(`^\\s*sources?${PARTS}[a-z]{0,6}$`, "i"), bare: new RegExp(`^${PARTS}[a-z]{0,6}$`, "i") };
const MAX_LENGTH = 1000;
/** Before spaces are collapsed. Without a limit, an open bracket and endless spaces are read again for every token. */
const MAX_RAW_LENGTH = 4000;
/** Spaces held back, because they go when the citation after them goes. */
const MAX_GAP = 8;

/** 【】 is what models write for citations, so a bare number counts there; `[1]` and `(1)` may be footnotes. */
const kindOf = (bracket: string) => (bracket === "【" ? "bare" : "named");
/** Same width for every spelling, without the line reference in `1†L3-L5`. Null: too long to be a citation. */
function plain(body: string): string | null {
  if (body.length > MAX_RAW_LENGTH) return null;
  const text = body.normalize("NFKC").replace(/\s+/g, " ");
  return text.length > MAX_LENGTH ? null : text.replace(/†[^,;†]*/g, "");
}

/** The source ranges a bracket cites, or null when it is ordinary text. */
function parseCitation(bracketed: string): [number, number][] | null {
  const body = plain(bracketed.slice(1, -1));
  if (body === null || !WHOLE[kindOf(bracketed[0]!)].test(body)) return null;
  const numbers = body
    .replace(/chunks?[\s#]*\d+(?:\s*[\u2010-\u2015-]\s*\d+)?/gi, "") // "Source 1, chunk 9"
    .replace(/([:,]\s*|^\s*)(?:19|20)\d\d(?:\s*[\u2010-\u2015-]\s*(?:19|20)?\d\d)?(?!\d)/g, "$1"); // "Source: 2023", "Source: 2019-2021"
  const ranges = [...numbers.matchAll(/(\d+)(?:[.:]\d+)?(?:\s*[\u2010-\u2015-]\s*(\d+))?/g)].map((m): [number, number] => {
    const a = Number(m[1]);
    const b = m[2] === undefined ? a : Number(m[2]);
    return [Math.min(a, b), Math.max(a, b)];
  });
  return ranges.length ? ranges : null;
}

/** 【】 is also ordinary CJK punctuation. A quantity, a time or a heading number is not a citation. */
function isCjkText(bracketed: string, atLineStart: boolean): boolean {
  if (kindOf(bracketed[0]!) !== "bare" || /source|†/i.test(bracketed)) return false;
  const body = bracketed.slice(1, -1).normalize("NFKC");
  return atLineStart || /\d[.:]\d|\d,\d{3}/.test(body) || (body.match(/\d+/g) ?? []).some((n) => Number(n) > LIMITS.sourcesPerAnswer);
}

// ---------------------------------------------------------------- links

const LABEL = "!?\\[([^[\\]\\n]{0,300})";
/** `[label](target)`, `![alt](target)`, `![alt][ref]`. */
const LINK = new RegExp(`${LABEL}\\](?:\\(((?:[^()\\n]|\\([^()\\n]*\\))*)\\)|\\[[^[\\]\\n]{0,300}\\])`, "y");
/** The rest of the buffer, when it is the start of one. */
const LINK_START = new RegExp(`${LABEL}(?:\\](?:\\(((?:[^()\\n]|\\([^()\\n]*\\))*(?:\\([^()\\n]*)?)|\\[[^[\\]\\n]{0,300})?)?$`, "y");
/** Enough of a target to tell whether it is an address. */
const TARGET_START = 100;

const matchAt = (pattern: RegExp, text: string, at: number) => {
  pattern.lastIndex = at;
  return pattern.exec(text);
};

// ---------------------------------------------------------------- code

/**
 * What a Markdown renderer shows as code. Where the two could differ, text counts as not code (a fence in a
 * quote, a span over two lines): a wrong guess the other way would let an image through.
 */
const FENCE = /( {0,8})(`{3,}|~{3,})([^\n]{0,200})(\n|$)/y;
const FENCE_START = /^ {0,8}(?:`{1,2}|~{1,2})?$/;
const SPAN = /(`{1,10})(?!`)[^\n]{0,300}?(?<!`)\1(?!`)/y;
const MAX_SPAN = 330;

// ---------------------------------------------------------------- metadata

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

/**
 * Removing something puts its neighbours side by side, and `https:[//evil.example/x](//y)` or
 * `<allowed URL>[data](//y)` would become an address that was never checked. So text that follows such a
 * seam gets a space when it could continue an address. After an allowed URL an opening bracket could too, and
 * right after it ("url") anything but the punctuation that ends a sentence.
 */
type Seam = "" | "removed" | "url" | "after-url";
const SENTENCE_END = /^[.,;:!?*_~)]*/;
const NO_CONTINUATION = /^[^\p{L}\p{N}%/\s<>]*/u;
const NO_URL_CONTINUATION = /^[^\p{L}\p{N}%/\s<>[(【［（|\\]*/u;
const CONTINUES = /[^\s<>\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}]/u;

/** Checks text piece by piece. `scan` returns what is safe to pass on and how much of `buf` that used up. */
function createScanner(allowed: Set<number>, urls: AllowedUrls) {
  const dropped = { citations: 0, links: 0 };
  let last = ""; // previous character of the original text
  let word = ""; // the word being passed on, for hosts written without a scheme
  let seam: Seam = "";
  let fence: { mark: string; indent: number } | null = null; // the code fence the text is in
  let span = 0; // how much of the coming text is inline code

  /** Follow code fences, at the start of a line. False: the line has to be longer to tell. */
  function readFence(buf: string, at: number, final: boolean): boolean {
    const found = matchAt(FENCE, buf, at);
    if (!final && (found ? !found[4] : buf.length - at <= 10 && FENCE_START.test(buf.slice(at)))) return false;
    const indent = matchAt(/ */y, buf, at)![0].length;
    if (fence && indent < fence.indent && buf[at + indent] !== "\n") fence = null; // its list item has ended
    if (!found) return true;
    const [, , mark, info] = found;
    if (!fence) {
      if (mark![0] === "~" || !info!.includes("`")) fence = { mark: mark!, indent };
    } else if (mark!.startsWith(fence.mark) && !info!.trim()) fence = null;
    return true;
  }

  function cite(bracketed: string, gap: string): string | null {
    // `cfg[source 5]` is code. Models capitalise the word, or put a space before the bracket.
    if (!gap && /^\[\s*source/.test(bracketed) && /\w/.test(last)) return null;
    const ranges = parseCitation(bracketed);
    if (!ranges || isCjkText(bracketed, last === "" || last === "\n")) return null;
    const kept = new Set<number>();
    let bad = 0;
    for (const [first, end] of ranges) {
      const valid = [...allowed].filter((n) => n >= first && n <= end);
      valid.forEach((n) => kept.add(n));
      if (valid.length !== end - first + 1) bad++;
    }
    dropped.citations += bad;
    if (!bad && !/^[【［]/.test(bracketed)) return bracketed;
    return [...kept].map((n) => `[Source ${n}]`).join(" ");
  }

  /** A complete text inside another one, such as a link's label. */
  function inner(text: string): string {
    const outer = { last, word, seam, fence, span };
    last = word = seam = "";
    fence = null;
    span = 0;
    const { out } = scan(text, true);
    ({ last, word, seam, fence, span } = outer);
    return out;
  }

  function link(match: RegExpExecArray, inCode: boolean): string | null {
    const [whole, label, target] = match;
    const image = whole.startsWith("!");
    if (image && !inCode) {
      dropped.links++;
      return "";
    }
    if (target === undefined || !looksLikeTarget(target.slice(0, TARGET_START))) return null;
    const [, open, address, title] = target.trim().match(/^(<?)((?<=<)[^>]*|\S*)([\s\S]*)$/)!;
    const spelling = urls.spelling(address!);
    if (image) {
      if (spelling !== null) return `![${label}](${open}${spelling}${title})`;
      dropped.links++;
      return "";
    }
    const cited = parseCitation(`[${label}]`) !== null;
    const text = inner(cited ? `[${label}]` : label!);
    if (spelling !== null) return `${cited ? text : `[${text}]`}(${open}${spelling}${title})`;
    dropped.links++;
    return text;
  }

  /**
   * @param final No more input follows, so nothing is held back.
   * @returns `metadata`: `used` stops at the start of a metadata block.
   */
  function scan(buf: string, final: boolean): { out: string; used: number; metadata: boolean } {
    let out = "";
    let at = 0;
    let spanEnd = span;
    let gap = ""; // spaces not passed on yet: they go when the citation or image after them goes

    const pass = (text: string) => {
      if (gap) seam = "";
      if (seam === "removed" && text.startsWith("[")) seam = "";
      if (seam === "url" && text) {
        const end = text.match(SENTENCE_END)![0].length;
        if (end < text.length) {
          if (isUrlChar(text[end]!)) {
            text = `${text.slice(0, end)} ${text.slice(end)}`;
            seam = "";
          } else seam = "after-url";
        }
      }
      if (seam && seam !== "url" && text) {
        const skip = text.match(seam === "after-url" ? NO_URL_CONTINUATION : NO_CONTINUATION)![0].length;
        if (skip < text.length) {
          if (CONTINUES.test(text[skip]!)) text = `${text.slice(0, skip)} ${text.slice(skip)}`;
          seam = "";
        }
      }
      out += gap + text;
      gap = "";
    };
    /** Replace `length` characters. An empty replacement takes the spaces before it along. */
    const replace = (length: number, text: string, after: Seam = "") => {
      // `[Source 1]` and `[link removed]` keep the two sides apart. A label does not, on either side of it.
      if (after === "removed" && text.startsWith("[")) after = "";
      if (after === "removed" && !gap && /\S/.test(last)) seam ||= after;
      if (text) pass(text);
      else {
        gap = "";
      }
      if (after && (after === "url" || !seam.endsWith("url"))) seam = after;
      at += length;
      last = buf[at - 1]!;
      word = "";
    };
    const stop = (used: number, metadata = false) => {
      span = Math.max(0, spanEnd - used);
      return { out, used, metadata };
    };
    const hold = () => stop(at - gap.length);

    while (at < buf.length) {
      const c = buf[at]!;
      const rest = () => buf.slice(at);

      if (!gap && (last === "" || last === "\n") && !readFence(buf, at, final)) return hold();
      if (c === "`" && !fence && at >= spanEnd && (gap || !/[`\\]/.test(last))) {
        const found = matchAt(SPAN, buf, at);
        const end = at + (found?.[0].length ?? 0);
        if (!final && (found ? end === buf.length : buf.length - at <= MAX_SPAN && !rest().includes("\n"))) return hold();
        if (found) spanEnd = end;
      }

      if (c === " " || c === "\t" || c === "\u00a0" || c === "\u202f") {
        gap += c;
        at++;
        if (gap.length > MAX_GAP) {
          out += gap[0];
          gap = gap.slice(1);
          last = c; // no longer at the start of a line, however the text is cut
        }
        continue;
      }

      if (c === "<") {
        const tail = buf.slice(at, at + OPEN.length);
        if (tail === OPEN) {
          const next = buf.slice(at + OPEN.length);
          if (/^\s{0,1000}(?:\{|```)/.test(next)) {
            pass("");
            return stop(at, true);
          }
          if (/^\s{0,1000}`{0,2}$/.test(next)) {
            if (!final) return hold(); // can't tell yet
            pass("");
            return stop(buf.length);
          }
          replace(OPEN.length, MENTION);
          continue;
        }
        if (!final && OPEN.startsWith(tail)) return hold();
      }

      if (c === "[" || c === "!") {
        const found = matchAt(LINK, buf, at);
        const text = found && link(found, fence !== null || at < spanEnd);
        if (found && text !== null) {
          replace(found[0].length, text, text === found[0] ? "" : "removed");
          continue;
        }
        if (!final && !found) {
          const start = c === "!" && at === buf.length - 1 ? [] : matchAt(LINK_START, buf, at);
          const target = start?.[2];
          if (start && (c === "!" || target === undefined || target.length < TARGET_START || looksLikeTarget(target.slice(0, TARGET_START)))) return hold();
        }
      }

      if (c in PAIRS) {
        const found = matchAt(CITATION_AT[c]!, buf, at);
        const text = found && cite(found[0], gap);
        if (found && text !== null) {
          replace(found[0].length, text, text === found[0] ? "" : "removed");
          continue;
        }
        if (!final && !found) {
          const body = plain(buf.slice(at + 1));
          if (body !== null && ("sources".startsWith(body.trim().toLowerCase()) || PARTIAL[kindOf(c)].test(body))) return hold();
        }
      }

      if (/[hfw]/i.test(c)) {
        const found = matchAt(FULL_URL, buf, at);
        if (found) {
          const end = at + found[0].length;
          if (!final && end === buf.length) return hold();
          const [url, trailing] = splitTrailing(visible(found[0]));
          const spelling = urls.spelling(url);
          if (spelling !== null) replace(found[0].length, spelling + trailing, "url");
          else {
            dropped.links++;
            replace(found[0].length, REMOVED_LINK + trailing);
          }
          continue;
        }
        if (!final && buf.length - at < 8 && SCHEMES.some((s) => s.startsWith(rest().toLowerCase()))) return hold();
      }

      if ((c === "/" || c === "?" || c === "#") && !gap && HOST.test(word)) {
        let found = matchAt(TAIL, buf, at)![0];
        if (!final && at + found.length === buf.length) return hold();
        // A second address glued to this one gets its own check, unless the texts have the two together.
        if (urls.spelling(word + found) === null) found = found.split(GLUED_URL, 1)[0]!;
        const [tail, trailing] = splitTrailing(visible(found));
        const spelling = urls.spelling(word + tail);
        // Elsewhere only a path that carries data counts: losing ordinary text is worse than an address without a scheme.
        const changed = /^\/.*?(?:\?[^=]*=|%[0-9a-f]{2})/i.test(tail) || /^www\./i.test(word) || urls.knowsHost(word);
        if (tail.length > 1 && changed && spelling === null) {
          dropped.links++;
          replace(found.length, trailing, "removed"); // the host alone carries nothing
        } else replace(found.length, spelling === null ? found : spelling.replace(/^[^/?#]*/, "") + trailing, "url");
        continue;
      }

      word = WORD_CHAR.test(c) ? (gap ? c : (word + c).slice(-300)) : "";
      pass(c);
      last = c;
      at++;
    }
    if (final) pass("");
    return hold();
  }

  return { scan, inner, dropped };
}

const CITATION_AT = Object.fromEntries(Object.entries(PAIRS).map(([open, close]) => [open, new RegExp(`\\${open}${NOT_BRACKET}\\${close}`, "y")]));

/** The link check for finished output without numbered sources, such as a summary. No citation is valid there. */
export function linkRemover(givenTexts: Iterable<string>): (text: string) => string {
  return createScanner(new Set(), urlsIn(givenTexts)).inner;
}

/**
 * @param allowedSources Numbers the answer may cite.
 * @param givenTexts Source texts, their names and the question: the only places an address may come from.
 */
export function createAnswerFilter(allowedSources: Iterable<number>, givenTexts: Iterable<string> = []) {
  const allowed = new Set(allowedSources);
  const scanner = createScanner(allowed, urlsIn(givenTexts));
  let buf = "";
  let inMetadata = false;

  const checkedMetadata = (json: string): AnswerMetadata => {
    const metadata = parseAnswerMetadata(json);
    const clean = (list: string[]) => list.map(scanner.inner).filter((s) => s.trim());
    return {
      ...metadata,
      sources_used: metadata.sources_used.filter((n) => allowed.has(n)),
      key_entities: clean(metadata.key_entities),
      follow_up_questions: clean(metadata.follow_up_questions),
    };
  };

  return {
    push(text: string): string {
      buf += text;
      if (inMetadata) return "";
      const { out, used, metadata } = scanner.scan(buf, false);
      buf = buf.slice(used);
      inMetadata = metadata;
      return out;
    },
    end(): string {
      let rest = buf;
      let text = "";
      buf = "";
      if (!inMetadata) {
        const { out, used, metadata } = scanner.scan(rest, true);
        if (!metadata) return out;
        text = out; // the block was in text that was still held back
        rest = rest.slice(used);
      }
      const { before, json, after } = splitMetadata(rest);
      text += scanner.scan(before, true).out;
      return json === null ? text : `${text}${OPEN}${JSON.stringify(checkedMetadata(json))}${CLOSE}${scanner.scan(after, true).out}`;
    },
    get droppedCitations() {
      return scanner.dropped.citations;
    },
    get removedLinks() {
      return scanner.dropped.links;
    },
  };
}
export type AnswerFilter = ReturnType<typeof createAnswerFilter>;

/** The filter for an answer to `question` made from `sources`. A user may ask about a URL, so the question counts too. */
export const answerFilterFor = (sources: AnswerSource[], question: string) =>
  createAnswerFilter(sources.map((s) => s.n), [question, ...sources.flatMap((s) => [s.documentName, s.content])]);

/** Counts for the request log; nothing when the answer was left alone. */
export const filterCounts = (f: AnswerFilter) => ({
  ...(f.droppedCitations > 0 && { droppedCitations: f.droppedCitations }),
  ...(f.removedLinks > 0 && { removedLinks: f.removedLinks }),
});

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
