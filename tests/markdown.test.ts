import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import Markdown from "@/components/Markdown";
import { parseInline, parseMarkdown, type Block, type Inline } from "@/lib/client/markdown";

const html = (text: string, streaming = false) =>
  renderToStaticMarkup(createElement(Markdown, { text, streaming, onCitationClick: streaming ? undefined : () => {} }));
/** Elements without attributes, and without the spans that only carry text. */
const shape = (text: string, streaming = false) =>
  html(text, streaming).replace(/<(\/?[a-z0-9]+)[^>]*>/g, "<$1>").replace(/<\/?(span|div)>/g, "");
const visible = (text: string, streaming = false) =>
  html(text, streaming).replace(/<[^>]*>/g, "").replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"').replace(/&#x27;/g, "'").replace(/&amp;/g, "&");
const letters = (s: string) => s.replace(/[^\p{L}\p{N}]/gu, "");

describe("the subset", () => {
  it.each([
    ["**bold** and *italic* and _italic_", "<p><strong>bold</strong> and <em>italic</em> and <em>italic</em></p>"],
    ["***both***", "<p><em><strong>both</strong></em></p>"],
    ["**a *b* c**", "<p><strong>a <em>b</em> c</strong></p>"],
    ["**a *b***", "<p><strong>a <em>b</em></strong></p>"],
    ["`a * b * c`", "<p><code>a * b * c</code></p>"],
    ["``a ` b``", "<p><code>a ` b</code></p>"],
    ["## Title\ntext", "<h3>Title</h3><p>text</p>"],
    ["- a\n- b", "<ul><li>• a</li><li>• b</li></ul>"],
    ["3. a\n4) b", "<ol><li>3. a</li><li>4) b</li></ol>"],
    ["1. a\n   - b\n2. c", "<ol><li>1. a<ul><li>• b</li></ul></li><li>2. c</li></ol>"],
    ["1. a\n\n2. b", "<ol><li>1. a</li><li>2. b</li></ol>"],
    ["```py\nx = '*a*'\n\n# no\n```\nafter", "py<pre>x = &#x27;*a*&#x27;\n\n# no</pre><p>after</p>"],
    ["| A | B |\n|---|:-:|\n| 1 | **2** |", "<table><thead><tr><th>A</th><th>B</th></tr></thead><tbody><tr><td>1</td><td><strong>2</strong></td></tr></tbody></table>"],
    ["这是**重点**内容", "<p>这是<strong>重点</strong>内容</p>"],
  ])("%j", (text, expected) => expect(shape(text)).toBe(expected));
});

describe("text that only looks like Markdown is left exactly as it is", () => {
  it.each([
    "snake_case and __init__ and a_b_c, _private",
    "2*3*4 = 24 and 2 * 3 * 4",
    "**never closed",
    "*never closed",
    "a ` lone tick",
    "5* hotel, 4** rating",
    "#hashtag and #1",
    "It happened in\n1999. Then it ended.",
    "a | b",
    "x\n---\ny",
    "> quote",
    "+ 20% on last year",
    "+ €5 more",
    "\\[ \\frac{840-700}{700} \\times 100\\% = 20\\% \\]",
    "$x^2$ and \\( a+b \\) and x_i + y_i",
    "\\*not italic\\*",
    "C:\\dir\\*.txt",
    "[text](https://a.test/x_y_z) ![alt](https://a.test/i.png)",
    "<b>bold</b> <img src=x> &amp; &lt;",
    "line one\nline two",
  ])("%j", (text) => expect(visible(text)).toBe(text));

  it("keeps table cells beyond the header, escaped pipes and pipes in code", () => {
    const text = "| A | B |\n|---|---|\n| 1 | 2 | extra |\n| a\\|b | `c|d` |";
    expect(visible(text)).toBe("AB12extraa|bc|d");
  });

  it("an unclosed fence is code to the end", () => {
    expect(shape("```\na\nb")).toBe("<pre>a\nb</pre>");
  });
});

describe("citations are buttons everywhere", () => {
  it.each([
    "x [Source 1]",
    "**x [Source 1]**",
    "*x [Source 1]*",
    "`[Source 1]`",
    "# x [Source 1]",
    "- x [Source 1]",
    "| a [Source 1] |\n|---|\n| b |",
    "| a |\n|---|\n| b [Source 1] |",
    "```\n[Source 1]\n```",
  ])("%j", (text) => {
    expect(html(text)).toMatch(/<button[^>]*>\[Source 1\]<\/button>/);
    expect(html(text)).not.toContain("disabled");
    expect(html(text, true)).toMatch(/<button[^>]*disabled[^>]*>\[Source 1\]<\/button>/);
  });
});

const SAMPLE = `# Report on snake_case

**Growth** was *20%* [Source 1], see \`a_b\` and 2*3*4.

1. First **point [Source 2]**
   - nested _one_
   - nested two
2. Second

| Metric | Last **year** |
|:-------|-----:|
| Sales | 840 [Source 3] |
| Cost \`x|y\` | 700 |

\`\`\`python
def f(a_b):
    return a_b * 2
\`\`\`

Done: **all good**.`;

describe("while the answer is being written", () => {
  it("every prefix keeps every letter, and the finished text renders the same as a whole", () => {
    for (let end = 0; end <= SAMPLE.length; end++) {
      const part = SAMPLE.slice(0, end);
      expect(letters(visible(part)), `finished at ${end}`).toBe(letters(part));
      // A number at the start of the last line may be a list marker: it waits for the next character.
      const settled = part.replace(/(^|\n)\s*\d{1,9}[.)]?\s*$/, "");
      expect(letters(visible(part, true)), `streaming at ${end}`).toBe(letters(settled));
    }
  });

  it("no marker shows up before its construct does", () => {
    for (let end = 1; end <= SAMPLE.length; end++) {
      const seen = visible(SAMPLE.slice(0, end), true).replace("2*3*4", "").replace("a_b * 2", "").replace("x|", "x"); // text, not markers
      expect(seen, `at ${end}`).not.toMatch(/\*\*|`|^#|\n#|\||:?-{2,}/);
    }
  });

  it("bold and code show as such before they are closed", () => {
    expect(shape("a **bo", true)).toBe("<p>a <strong>bo</strong></p>");
    expect(shape("a **bold*", true)).toBe("<p>a <strong>bold</strong></p>");
    expect(shape("a `co", true)).toBe("<p>a <code>co</code></p>");
    expect(shape("a **bo")).toBe("<p>a **bo</p>");
  });

  it("settled blocks do not change when more text arrives", () => {
    for (let end = 1; end < SAMPLE.length; end++) {
      const blocks = parseMarkdown(SAMPLE.slice(0, end), true);
      const whole = parseMarkdown(SAMPLE);
      expect(blocks.slice(0, -1), `at ${end}`).toEqual(whole.slice(0, Math.max(0, blocks.length - 1)));
    }
  });
});

it("nesting is capped, so hostile input cannot overflow the stack", () => {
  const depth = (nodes: Inline[]): number => Math.max(0, ...nodes.map((n) => (typeof n === "string" || n.type === "code" ? 0 : 1 + depth(n.children))));
  expect(depth(parseInline("*a ".repeat(5000) + "b*".repeat(5000)))).toBeLessThan(30);
  const list = parseMarkdown(Array.from({ length: 200 }, (_, i) => `${"  ".repeat(i)}- x`).join("\n"))[0] as Extract<Block, { type: "list" }>;
  expect(Math.max(...list.items.map((i) => i.level))).toBeLessThan(8);
});

describe("parsing is linear in the length of the text", () => {
  const units: Record<string, string> = {
    stars: "*", "open stars": "*a ", "open bold": "**a ", "closed bold": "**a** ", underscores: "_a ", mixed: "*a _b ", ticks: "`",
    "growing ticks": "` `` ``` ", pipes: "|", rows: "|a|b\n", "delimiter rows": "|-|-\n", spaces: " ", newlines: "\n", "blank items": "- a\n\n",
    hashes: "#", "headings ": "# a\n", items: "- a\n", deep: "    - a\n", fences: "```\n", tildes: "~~~\na\n", digits: "1", brackets: "[Source ", backslashes: "\\*",
    "word and tick": "a`",
  };
  // Retried because a busy machine can stall one run; quadratic code fails every time.
  it.each(Object.entries(units))("%s", { retry: 3 }, (_name, unit) => {
    const run = (size: number) => {
      const text = unit.repeat(Math.ceil(size / unit.length));
      let best = Infinity;
      for (let k = 0; k < 3; k++) {
        const start = performance.now();
        parseMarkdown(text);
        parseMarkdown(text, true);
        best = Math.min(best, performance.now() - start);
      }
      return best;
    };
    run(20_000);
    // 16 times the text: about 16 times the work when linear, 256 when quadratic. The floor absorbs timer noise.
    expect(run(320_000)).toBeLessThan(Math.max(run(20_000), 1) * 70);
  });
});
