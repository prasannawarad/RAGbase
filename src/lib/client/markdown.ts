/**
 * The Markdown subset shown in answers: bold, italic, inline and fenced code, headings, lists and tables.
 * This only builds a tree; components/Markdown.tsx turns it into a fixed set of elements. There is no node
 * for a link, an image or HTML, so that syntax stays visible text (docs/ARCHITECTURE.md D8.4).
 *
 * Rules that differ from CommonMark, all to keep text intact:
 *  - `*` and `_` inside a word are text (2*3*4, snake_case), and so is `__` (__init__).
 *  - list markers keep the number the model wrote; extra table cells are kept; backslashes stay.
 *  - anything unclosed is text.
 * Every step is linear in the length of the text, and nesting is capped.
 */

export type Inline = string | { type: "strong" | "em"; children: Inline[] } | { type: "code"; text: string };
export type ListItem = { marker: string; ordered: boolean; level: number; children: Inline[] };
export type Block =
  | { type: "paragraph"; children: Inline[] }
  | { type: "heading"; level: number; children: Inline[] }
  | { type: "code"; info: string; text: string }
  | { type: "list"; items: ListItem[] }
  | { type: "table"; head: Inline[][]; rows: Inline[][][] };

const MAX_NESTING = 12;
const MAX_LIST_LEVEL = 5;

/** Letters and digits of scripts that separate words with spaces. In others (这是**重点**内容) markers sit between letters. */
const WORD = /[\p{L}\p{N}]/u;
const NO_SPACES = /[\p{Script=Han}\p{Script=Hiragana}\p{Script=Katakana}\p{Script=Hangul}\p{Script=Thai}\p{Script=Lao}\p{Script=Khmer}\p{Script=Myanmar}]/u;
const isWord = (c: string) => WORD.test(c) && !NO_SPACES.test(c);
const isSpace = (c: string) => c === "" || /\s/.test(c);

type Run = { at: number; length: number };

/** Runs of backticks, and for each the index of the next run of the same length (a code span's end). */
function backtickRuns(text: string): { runs: Run[]; closer: (number | undefined)[] } {
  const runs = Array.from(text.matchAll(/`+/g), (m) => ({ at: m.index, length: m[0].length }));
  const closer: (number | undefined)[] = [];
  const nextOfLength = new Map<number, number>();
  for (let i = runs.length - 1; i >= 0; i--) {
    closer[i] = nextOfLength.get(runs[i]!.length);
    nextOfLength.set(runs[i]!.length, i);
  }
  return { runs, closer };
}

/** Code spans in order, and where an unclosed one starts (if any). They win over every other marker. */
function codeSpans(text: string): { spans: { from: number; to: number; ticks: number }[]; unclosed: Run | null } {
  const { runs, closer } = backtickRuns(text);
  const spans = [];
  let unclosed: Run | null = null;
  for (let i = 0; i < runs.length; i++) {
    const end = closer[i];
    if (end === undefined) {
      unclosed ??= runs[i]!;
      continue;
    }
    spans.push({ from: runs[i]!.at, to: runs[end]!.at + runs[end]!.length, ticks: runs[i]!.length });
    i = end;
  }
  return { spans, unclosed };
}

/**
 * `open`: this is the end of an answer still being written. Bold and code that have started are shown as such
 * before their closing marker arrives, and a marker at the very end waits for the next character, so nothing
 * changes its look a moment later.
 */
export function parseInline(source: string, open = false): Inline[] {
  const text = open ? source.replace(/(^|[^*_`])([*_`]{1,3})$/, "$1") : source;
  const { spans, unclosed } = codeSpans(text);
  if (open && unclosed && !spans.some((s) => s.from > unclosed.at)) {
    spans.push({ from: unclosed.at, to: text.length + unclosed.length, ticks: unclosed.length });
  }

  const out: Inline[] = [];
  /** Markers that may still be closed. `at` is their index in `out`, where they stand as text until then. */
  const openers: { char: string; length: number; at: number }[] = [];
  const waiting: Record<string, number> = { "*": 0, _: 0 };
  const drop = () => waiting[openers.pop()!.char]!--;
  const wrap = (at: number, length: number) => {
    const children = out.splice(at + 1).filter((n) => n !== "");
    out.push({ type: length === 2 ? "strong" : "em", children });
  };

  const markers = (from: number, to: number) => {
    let last = from;
    // Search the slice only: looking past `to` for every code span would be quadratic.
    for (const m of text.slice(from, to).matchAll(/\*+|_+/g)) {
      const start = from + m.index;
      const char = m[0][0]!;
      const before = start ? text[start - 1]! : "";
      const after = text[start + m[0].length] ?? "";
      if (m[0].length > (char === "_" ? 1 : 3) || before === "\\") continue;
      const canClose = !isSpace(before) && !isWord(after);
      const canOpen = !isSpace(after) && !isWord(before);
      if (!canOpen && !(canClose && waiting[char])) continue;

      out.push(text.slice(last, start));
      last = start + m[0].length;
      let left = m[0].length;
      while (left && canClose && waiting[char]) {
        while (openers.at(-1)!.char !== char) drop();
        const opener = openers.at(-1)!;
        const length = opener.length >= 2 && left >= 2 ? 2 : 1;
        // A lone closing * must not cut a ** in half, nor the other way round: both would show a stray star.
        if (length === 1 && (opener.length === 2 || left === 2)) {
          if (opener.length !== 2) break;
          drop();
          continue;
        }
        wrap(opener.at, length);
        opener.length -= length;
        left -= length;
        out[opener.at] = char.repeat(opener.length);
        if (!opener.length) drop();
      }
      if (!left) continue;
      if (canOpen && openers.length < MAX_NESTING) {
        openers.push({ char, length: left, at: out.length });
        waiting[char]!++;
      }
      out.push(char.repeat(left));
    }
    out.push(text.slice(last, to));
  };

  let at = 0;
  for (const { from, to, ticks } of spans) {
    markers(at, from);
    out.push({ type: "code", text: text.slice(from + ticks, to - ticks) });
    at = to;
  }
  if (at < text.length) markers(at, text.length);

  if (open) {
    for (; openers.length; drop()) {
      const { at: start, length } = openers.at(-1)!;
      if (length !== 2) continue;
      wrap(start, 2);
      out[start] = "";
    }
  }
  return mergeText(out);
}

function mergeText(nodes: Inline[]): Inline[] {
  const merged: Inline[] = [];
  let run: string[] = [];
  const flush = () => {
    if (run.length) merged.push(run.join(""));
    run = [];
  };
  for (const n of nodes) {
    if (typeof n === "string") {
      if (n) run.push(n);
    } else {
      flush();
      merged.push("children" in n ? { ...n, children: mergeText(n.children) } : n);
    }
  }
  flush();
  return merged;
}

/** Cells of a table line. A pipe in a code span (also an `open` one, see parseInline) or after a backslash is part of the cell. */
function splitRow(line: string, open = false): string[] {
  const text = line.trim();
  const { spans, unclosed } = codeSpans(text);
  if (open && unclosed && !spans.some((s) => s.from > unclosed.at)) spans.push({ from: unclosed.at, to: text.length, ticks: 0 });
  const cells: string[] = [];
  let from = text.startsWith("|") ? 1 : 0;
  let s = 0;
  for (let i = from; i < text.length; i++) {
    while (s < spans.length && spans[s]!.to <= i) s++;
    if (s < spans.length && spans[s]!.from <= i) {
      i = spans[s]!.to - 1;
      continue;
    }
    if (text[i] !== "|" || text[i - 1] === "\\") continue;
    cells.push(text.slice(from, i));
    from = i + 1;
  }
  if (from < text.length) cells.push(text.slice(from));
  return cells.map((c) => c.trim().replace(/\\\|/g, "|"));
}

const isDelimiterRow = (line: string) => line.includes("|") && line.includes("-") && splitRow(line).every((c) => /^:?-+:?$/.test(c));

const HEADING = /^ {0,3}(#{1,6})[ \t]+(\S.*)$/;
/** "+ 20%" is an amount, not a bullet: hiding the sign would change what it says. */
const LIST_ITEM = /^([ \t]*)([-*]|\+(?![ \t]+\p{Sc}?\d)|\d{1,9}[.)])[ \t]+(\S.*)$/u;
const FENCE = /^([ \t]*)(`{3,}|~{3,})([^`]*)$/;
const indentOf = (space: string) => space.replace(/\t/g, "    ").length;

/** @param streaming The text is still growing, see parseInline. */
export function parseMarkdown(source: string, streaming = false): Block[] {
  const lines = source.replace(/\r\n?/g, "\n").split("\n");
  // A last line of nothing but markers can still become anything: wait for it. Never at the end of a finished answer.
  if (streaming && /^\s*([*_`~#+-]+|\d{1,9}[.)]?)\s*$/.test(lines.at(-1)!)) lines.pop();

  type Draft = Exclude<Block, { type: "code" }>;
  const blocks: Block[] = [];
  /** Inline text is parsed when a block is complete; `last` marks the one that is still being written. */
  const pending: ((last: boolean) => void)[] = [];
  const add = <B extends Draft>(block: B, fill: (last: boolean) => void) => {
    blocks.push(block);
    pending.push(fill);
  };

  let i = 0;
  const isTable = (at: number) => {
    const line = lines[at]!;
    if (!line.includes("|")) return false;
    const next = lines[at + 1];
    if (next !== undefined && isDelimiterRow(next) && splitRow(next).length === splitRow(line).length) return true;
    // Still being written: a first row that starts with a pipe, with at most part of its delimiter row.
    return streaming && line.trimStart().startsWith("|") && at + 2 >= lines.length && /^[\s|:-]*$/.test(next ?? "");
  };
  const startsBlock = (at: number, inParagraph: boolean) => {
    const line = lines[at]!;
    const item = LIST_ITEM.exec(line);
    // "It was\n1999. Then" is a sentence, not a list.
    if (item && !(inParagraph && /^\d/.test(item[2]!) && parseInt(item[2]!, 10) !== 1)) return true;
    return HEADING.test(line) || FENCE.test(line) || isTable(at);
  };

  while (i < lines.length) {
    const line = lines[i]!;
    if (!line.trim()) {
      i++;
      continue;
    }

    const fence = FENCE.exec(line);
    if (fence) {
      const [, space, ticks, info] = fence;
      const body: string[] = [];
      let closed = false;
      for (i++; i < lines.length && !closed; i++) {
        const trimmed = lines[i]!.trim();
        closed = trimmed.length >= ticks!.length && trimmed === ticks![0]!.repeat(trimmed.length);
        if (closed) continue;
        // Remove the fence's own indentation, never more.
        let cut = 0;
        while (cut < space!.length && /[ \t]/.test(lines[i]![cut] ?? "")) cut++;
        body.push(lines[i]!.slice(cut));
      }
      blocks.push({ type: "code", info: info!.trim(), text: body.join("\n") });
      pending.push(() => {});
      continue;
    }

    const heading = HEADING.exec(line);
    if (heading) {
      const block = { type: "heading" as const, level: heading[1]!.length, children: [] as Inline[] };
      add(block, (last) => (block.children = parseInline(heading[2]!, last)));
      i++;
      continue;
    }

    if (isTable(i)) {
      const block = { type: "table" as const, head: [] as Inline[][], rows: [] as Inline[][][] };
      const head = splitRow(line);
      const rows: string[][] = [];
      for (i += 2; i < lines.length && lines[i]!.includes("|"); i++) rows.push(splitRow(lines[i]!, streaming && i === lines.length - 1));
      add(block, (last) => {
        const cells = (row: string[], open: boolean) => row.map((c, k) => parseInline(c, open && k === row.length - 1));
        block.head = cells(head, last && !rows.length);
        block.rows = rows.map((r, k) => cells(r, last && k === rows.length - 1));
      });
      continue;
    }

    if (LIST_ITEM.test(line)) {
      const block = { type: "list" as const, items: [] as ListItem[] };
      const texts: string[][] = [];
      const indents: number[] = [];
      for (; i < lines.length; i++) {
        const current = lines[i]!;
        const item = LIST_ITEM.exec(current);
        if (item) {
          const indent = indentOf(item[1]!);
          // One space more is sloppy alignment, two or more is a sublist.
          while (indents.length && indent < indents.at(-1)!) indents.pop();
          if (!indents.length || (indent >= indents.at(-1)! + 2 && indents.length <= MAX_LIST_LEVEL)) indents.push(indent);
          block.items.push({ marker: item[2]!, ordered: /^\d/.test(item[2]!), level: indents.length - 1, children: [] });
          texts.push([item[3]!]);
          continue;
        }
        if (!current.trim()) {
          // The list goes on after a blank line only with another item or indented text.
          let next = i + 1;
          while (next < lines.length && !lines[next]!.trim()) next++;
          const line = lines[next];
          if (line === undefined || !(LIST_ITEM.test(line) || (/^([ ]{2}|\t)/.test(line) && !startsBlock(next, true)))) break;
          if (!LIST_ITEM.test(line)) texts.at(-1)!.push("");
          i = next - 1;
          continue;
        }
        if (!/^([ ]{2}|\t)/.test(current) || startsBlock(i, true)) break;
        texts.at(-1)!.push(current.trim());
      }
      add(block, (last) =>
        block.items.forEach((it, k) => (it.children = parseInline(texts[k]!.join("\n"), last && k === texts.length - 1)))
      );
      continue;
    }

    const paragraph = [line];
    for (i++; i < lines.length && lines[i]!.trim() && !startsBlock(i, true); i++) paragraph.push(lines[i]!);
    const block = { type: "paragraph" as const, children: [] as Inline[] };
    add(block, (last) => (block.children = parseInline(paragraph.join("\n"), last)));
  }

  pending.forEach((fill, k) => fill(streaming && k === pending.length - 1));
  return blocks;
}
