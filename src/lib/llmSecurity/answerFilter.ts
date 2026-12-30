/**
 * Output check for generated answers, usable on a stream. It removes citations of sources the model was
 * never given, and replaces the metadata block with one that passed the schema (or removes a half-written
 * one; the client then uses its defaults). All other text passes through unchanged.
 *
 * Text is held back only while it could still turn out to be a citation or the start of the block.
 */
import { parseAnswerMetadata } from "./metadata";

// `[Source 2]`, `[Sources 1, 2 and 4]`, `[Source 1, Source 3]`, `[source 1-3]`: only numbers and joiners.
const CITATION = /([ \t]{0,8})(\[sources?(?:[\s\d,;:&#–-]|and|sources?)*\])/gi;
const COULD_BE_CITATION = /^\[sources?[\s\d,;:&#–\-a-z]*$/i;
const MAX_HELD = 200;
const OPEN = "<metadata>";

/** Index from which `buf` must wait for more input. */
function holdFrom(buf: string): number {
  let from = buf.length;
  const bracket = buf.lastIndexOf("[");
  if (bracket >= 0 && buf.length - bracket <= MAX_HELD) {
    const tail = buf.slice(bracket);
    if ("[sources".startsWith(tail.toLowerCase()) || COULD_BE_CITATION.test(tail)) from = bracket;
  }
  const angle = buf.lastIndexOf("<");
  if (angle >= 0 && angle < from && OPEN.startsWith(buf.slice(angle))) from = angle;
  // Spaces before a dropped citation go with it.
  while (from > 0 && (buf[from - 1] === " " || buf[from - 1] === "\t")) from--;
  return from;
}

export function createAnswerFilter(allowedSources: Iterable<number>) {
  const allowed = new Set(allowedSources);
  let buf = "";
  let inMetadata = false;
  let droppedCitations = 0;

  const checkCitations = (text: string) =>
    text.replace(CITATION, (whole, space: string, citation: string) => {
      const kept = new Set<number>();
      let bad = 0;
      for (const m of citation.matchAll(/(\d+)(?:\s*[–-]\s*(\d+))?/g)) {
        const first = Number(m[1]);
        const last = m[2] === undefined ? first : Number(m[2]);
        const valid = [...allowed].filter((n) => n >= first && n <= last);
        valid.forEach((n) => kept.add(n));
        if (valid.length !== last - first + 1) bad++;
      }
      if (!bad) return whole;
      droppedCitations += bad;
      return kept.size ? space + [...kept].map((n) => `[Source ${n}]`).join(" ") : "";
    });

  return {
    push(text: string): string {
      buf += text;
      if (inMetadata) return "";
      const open = buf.indexOf(OPEN);
      const cut = open >= 0 ? open : holdFrom(buf);
      inMetadata = open >= 0;
      const ready = buf.slice(0, cut);
      buf = buf.slice(cut);
      return checkCitations(ready);
    },
    end(): string {
      const rest = buf;
      buf = "";
      if (!inMetadata) return checkCitations(rest);
      const block = rest.match(/^<metadata>([\s\S]*?)<\/metadata>([\s\S]*)$/);
      if (!block) return "";
      const metadata = parseAnswerMetadata(block[1]!);
      metadata.sources_used = metadata.sources_used.filter((n) => allowed.has(n));
      const after = block[2]!.replace(/<metadata>[\s\S]*?(?:<\/metadata>|$)/g, "");
      return `${OPEN}${JSON.stringify(metadata)}</metadata>${checkCitations(after)}`;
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
