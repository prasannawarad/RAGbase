import { describe, expect, it } from "vitest";
import { LIMITS } from "@/lib/api/schemas";
import { chunkText } from "@/lib/chunker";

const sentence = (n: number) => `This is sentence number ${n} in the test document.`;

describe("chunkText", () => {
  it("returns a single chunk for short text", () => {
    const chunks = chunkText("Hello world. Short text.");
    expect(chunks).toHaveLength(1);
    expect(chunks[0]!.index).toBe(0);
  });

  it("splits long text into multiple chunks near the target size", () => {
    const text = Array.from({ length: 60 }, (_, i) => sentence(i)).join(" ");
    const chunks = chunkText(text, { chunkSize: 200, overlap: 100 });
    expect(chunks.length).toBeGreaterThan(5);
    for (const c of chunks) expect(c.text.length).toBeLessThanOrEqual(200 + 100 + 60);
  });

  it("numbers chunks sequentially with stable ids", () => {
    const text = Array.from({ length: 30 }, (_, i) => sentence(i)).join(" ");
    const chunks = chunkText(text, { chunkSize: 150 });
    chunks.forEach((c, i) => {
      expect(c.index).toBe(i);
      expect(c.id).toBe(`chunk_${i}`);
    });
  });

  it("overlaps adjacent chunks by repeating trailing sentences", () => {
    const text = Array.from({ length: 30 }, (_, i) => sentence(i)).join(" ");
    const chunks = chunkText(text, { chunkSize: 200, overlap: 120 });
    const overlapped = chunks.slice(1).some((c, i) => {
      const lastSentenceOfPrev = chunks[i]!.text.split(/(?<=\.)\s/).pop()!;
      return c.text.includes(lastSentenceOfPrev);
    });
    expect(overlapped).toBe(true);
  });

  it("does not lose content: every sentence appears in some chunk", () => {
    const sentences = Array.from({ length: 25 }, (_, i) => sentence(i));
    const chunks = chunkText(sentences.join(" "), { chunkSize: 180 });
    const joined = chunks.map((c) => c.text).join(" ");
    for (const s of sentences) expect(joined).toContain(s);
  });
});

const collapse = (s: string) => s.replace(/\s+/g, " ").trim();

/**
 * The chunker may only cut the text and collapse whitespace: every chunk must be a contiguous piece
 * of the source (so nothing is added or rewritten), and every word of the source must survive.
 */
function expectFaithful(text: string, options?: Parameters<typeof chunkText>[1]) {
  const source = collapse(text);
  const chunks = chunkText(text, options).map((c) => collapse(c.text));
  for (const c of chunks) expect(source, `not in source: ${JSON.stringify(c)}`).toContain(c);
  for (const word of source.split(" ")) {
    expect(chunks.some((c) => c.includes(word)), `lost: ${JSON.stringify(word)}`).toBe(true);
  }
}

const CASES: [string, string][] = [
  ["decimals", "Availability was 99.5 percent. Latency fell from 3.14 s to .5 s, a ratio of 6.28."],
  ["versions", "Upgrade to v1.2.3 before Friday. Version 10.0.1-rc.2 is not supported."],
  ["URLs", "See https://example.com/docs/a.b?x=1.2&y=!z for details. Mirror: www.example.org/v2.0."],
  ["emails", "Write to first.last@mail.example.co.uk today. Do not reply to no-reply@x.io."],
  ["abbreviations", "The U.S. office opens at 9 a.m. sharp, e.g. on Mondays. Ask Dr. Vale."],
  ["ellipses", "Wait... then retry... It works… eventually. ...and that is all."],
  ["?! runs", "Really?! Yes!!! Are you sure??? Fine."],
  ["quotes after a full stop", 'He said "Stop." Then she left. (See the note.) \'Done.\' The end."'],
  ["leading punctuation", ".env files are ignored.\n.gitignore lists them.\n!important stays."],
  ["no punctuation", "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu"],
  ["newlines", "# Title\n\nFirst line without a stop\nSecond line.\r\nThird\tline  with   gaps.\n\n\n- item 1.5\n- item 2"],
  ["only punctuation", "... ?! ."],
];

describe("chunkText keeps the source text intact", () => {
  it.each(CASES)("%s: unchanged when it fits in one chunk", (_name, text) => {
    expectFaithful(text);
    expect(collapse(chunkText(text).map((c) => c.text).join(" "))).toBe(collapse(text));
  });

  it.each(CASES)("%s: faithful when cut into small chunks", (_name, text) => {
    for (const chunkSize of [20, 45, 90]) {
      for (const overlap of [0, 30, 100]) expectFaithful(text, { chunkSize, overlap });
    }
  });

  it("stays faithful on random mixtures of punctuation, spacing and words", () => {
    const atoms = ["a", "99", ".", ".", "!", "?", '"', ")", " ", " ", "\n", "…", "v1", "@", "/", "-"];
    let seed = 7;
    const random = (n: number) => (seed = (seed * 48271) % 2147483647) % n;
    for (let run = 0; run < 400; run++) {
      const text = Array.from({ length: 5 + random(120) }, () => atoms[random(atoms.length)]).join("");
      const chunkSize = 10 + random(60);
      const overlap = random(40);
      const source = collapse(text);
      for (const c of chunkText(text, { chunkSize, overlap })) expect(source).toContain(collapse(c.text));
      const kept = chunkText(text, { chunkSize, overlap }).map((c) => c.text).join("").replace(/\s/g, "");
      for (const word of source.split(" ").filter(Boolean)) expect(kept).toContain(word);
    }
  });

  it("returns nothing for empty or blank text", () => {
    expect(chunkText("")).toEqual([]);
    expect(chunkText(" \n\n ")).toEqual([]);
  });
});

describe("chunkText with very long runs that have no sentence break", () => {
  // POST /api/ingest rejects any chunk over LIMITS.chunkChars, failing the whole upload.
  const fits = (text: string, options?: Parameters<typeof chunkText>[1]) => {
    const chunks = chunkText(text, options);
    for (const c of chunks) expect(c.text.length).toBeLessThanOrEqual(LIMITS.chunkChars);
    return chunks;
  };

  it("wraps them at whitespace near the target size", () => {
    const text = Array.from({ length: 2000 }, (_, i) => `word${i}`).join(" ");
    const chunks = fits(text);
    for (const c of chunks) expect(c.text.length).toBeLessThanOrEqual(500);
    expectFaithful(text);
  });

  it("cuts a single token that could not be ingested whole, without altering it", () => {
    const token = "ab.cd".repeat(3000);
    const chunks = fits(`Start. ${token} End.`, { overlap: 300 });
    const source = `Start. ${token} End.`;
    for (const c of chunks) expect(source).toContain(c.text);
  });

  it("does not split an emoji or other surrogate pair when it has to cut a token", () => {
    for (const c of fits(`x${"😀".repeat(4000)}`)) expect(c.text).not.toMatch(/\p{Surrogate}/u);
  });

  describe("cuts inside a token only between whole characters as a reader sees them", () => {
    const boundaries = (text: string) =>
      new Set([...new Intl.Segmenter().segment(text)].map((s) => s.index).concat(text.length));

    it.each([
      ["family emoji (zero-width joiners)", "👨‍👩‍👧‍👦".repeat(1200)],
      ["letters with combining marks", `x${"e\u0301".repeat(6000)}`],
      ["flags (pairs of regional indicators)", `x${"🇵🇹".repeat(3000)}`],
    ])("%s", (_name, token) => {
      const allowed = boundaries(token);
      let offset = 0;
      for (const c of fits(token)) {
        const start = token.indexOf(c.text, offset);
        expect(start).toBeGreaterThanOrEqual(0);
        expect(allowed.has(start), `chunk starts inside a character at ${start}`).toBe(true);
        expect(allowed.has(start + c.text.length), `chunk ends inside a character at ${start + c.text.length}`).toBe(true);
        offset = start + c.text.length;
      }
    });

    it("still fits the API limit when one 'character' is longer than a chunk", () => {
      fits(`a${"\u0301".repeat(12_000)}`);
    });

    it("works where Intl.Segmenter does not exist", () => {
      const Segmenter = Intl.Segmenter;
      (Intl as { Segmenter?: unknown }).Segmenter = undefined;
      try {
        for (const c of fits(`x${"😀".repeat(4000)}`)) expect(c.text).not.toMatch(/\p{Surrogate}/u);
      } finally {
        (Intl as { Segmenter?: unknown }).Segmenter = Segmenter;
      }
    });
  });

  it("handles a multi-megabyte token quickly", () => {
    const started = Date.now();
    fits("a".repeat(5_000_000));
    expect(Date.now() - started).toBeLessThan(5000);
  });

  it("leaves an ordinary long sentence whole", () => {
    const long = `${"word ".repeat(150)}end.`;
    expect(chunkText(long)).toHaveLength(1);
  });

  it("stays fast on long runs of punctuation or spaces", () => {
    const started = Date.now();
    chunkText(`${".".repeat(200_000)}x ${" ".repeat(200_000)}y${'"'.repeat(200_000)} z`);
    expect(Date.now() - started).toBeLessThan(2000);
  });
});
