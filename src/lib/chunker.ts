export type ChunkRecord = {
  id: string;
  text: string;
  index: number;
  charStart: number;
  length: number;
  wordCount: number;
};

/**
 * A sentence ends at a newline, or at . ! or ? (plus any closing quotes or brackets) FOLLOWED BY
 * WHITESPACE. Splitting only where there is whitespace means rejoining with a space never rewrites the
 * text: "99.5", "v1.2.3", URLs and emails have no whitespace after their dots, so they stay whole.
 * The capture group keeps each terminator in the split result. (A lookbehind would read better, but this
 * module runs in the browser and Safari before 16.4 cannot even parse one.)
 */
const SENTENCE_BREAK = /(\n|[.!?]["'”’)\]}»]*(?=\s))/;

function splitSentences(text: string): string[] {
  const parts = text.split(SENTENCE_BREAK); // [body, terminator, body, terminator, ..., body]
  const sentences: string[] = [];
  for (let i = 0; i < parts.length; i += 2) sentences.push((parts[i]! + (parts[i + 1] ?? "")).trim());
  return sentences;
}

/**
 * A run with no sentence break (tables, logs, minified text) longer than this is cut further, because
 * POST /api/ingest rejects chunks over LIMITS.chunkChars (4000). The margin leaves room for the overlap.
 */
const MAX_SENTENCE_CHARS = 3500;

/**
 * Where to cut a token that has no whitespace: the last boundary at or before MAX_SENTENCE_CHARS that
 * does not split what a reader sees as one character (ZWJ emoji, letter + combining mark, flag).
 * Without Intl.Segmenter, or for a "character" longer than the window, only surrogate pairs are kept whole.
 */
function hardCut(text: string): number {
  if (text.length <= MAX_SENTENCE_CHARS) return text.length;
  if (typeof Intl.Segmenter === "function") {
    // Segmenting just a window near the cut keeps this cheap on very long tokens. The window starts on a
    // boundary of the token (position 0 of `text`) or far enough back to resynchronise.
    const from = MAX_SENTENCE_CHARS - 200;
    const around = new Intl.Segmenter().segment(text.slice(from, MAX_SENTENCE_CHARS + 200));
    const start = around.containing(MAX_SENTENCE_CHARS - from)?.index ?? 0;
    if (start > 0) return from + start;
  }
  const splitsPair = /[\uD800-\uDBFF]/.test(text[MAX_SENTENCE_CHARS - 1]!);
  return MAX_SENTENCE_CHARS - (splitsPair ? 1 : 0);
}

/** Ordinary sentences pass through whole. An oversized run is wrapped at whitespace near `target`. */
function wrapOversized(sentence: string, target: number): string[] {
  if (sentence.length <= MAX_SENTENCE_CHARS) return [sentence];
  const pieces: string[] = [];
  let rest = sentence;
  while (rest.length > target) {
    // Last whitespace within the target, else the first one after it.
    let cut = rest.slice(0, target + 1).search(/\s\S*$/);
    if (cut <= 0) cut = rest.slice(0, MAX_SENTENCE_CHARS + 1).search(/\s/);
    // A single token too long to ingest has to be cut inside.
    if (cut <= 0) cut = hardCut(rest);
    pieces.push(rest.slice(0, cut));
    rest = rest.slice(cut).trimStart();
  }
  if (rest) pieces.push(rest);
  return pieces;
}

export function chunkText(
  text: string,
  { chunkSize = 500, overlap = 100 }: { chunkSize?: number; overlap?: number } = {}
): ChunkRecord[] {
  const sentences = splitSentences(text).flatMap((s) => wrapOversized(s, chunkSize));
  const chunks: { text: string; sentences: string[] }[] = [];
  let current = "";
  let currentSentences: string[] = [];
  for (const sentence of sentences) {
    const trimmed = sentence.trim();
    if (!trimmed) continue;
    if ((current + " " + trimmed).length > chunkSize && current.length > 0) {
      chunks.push({ text: current.trim(), sentences: [...currentSentences] });
      const overlapText = currentSentences.slice(-2).join(" ");
      if (overlapText.length <= overlap) {
        current = overlapText + " " + trimmed;
        currentSentences = [...currentSentences.slice(-2), trimmed];
      } else {
        current = trimmed;
        currentSentences = [trimmed];
      }
    } else {
      current = current ? current + " " + trimmed : trimmed;
      currentSentences.push(trimmed);
    }
  }
  if (current.trim()) chunks.push({ text: current.trim(), sentences: currentSentences });
  return chunks.map((c, i) => ({
    id: `chunk_${i}`,
    text: c.text,
    index: i,
    charStart: text.indexOf(c.text.substring(0, 30)),
    length: c.text.length,
    wordCount: c.text.split(/\s+/).length,
  }));
}
