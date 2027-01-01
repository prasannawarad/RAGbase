import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import ChatMessageItem, { MessageBoundary } from "@/components/views/ChatMessageItem";
import { parseStreamedResponse, stoppedMessage } from "@/lib/client/chat";
import type { ChatMessage, FinalMessage } from "@/lib/client/types";

/** What useChat does with a raw answer, rendered by the real component. */
function render(raw: string) {
  const { answer, metadata } = parseStreamedResponse(raw);
  const msg: FinalMessage = {
    id: "m",
    role: "assistant",
    streaming: false,
    text: answer,
    confidence: metadata.confidence || "medium",
    sourcesUsed: metadata.sources_used || [],
    keyEntities: metadata.key_entities || [],
    followUps: metadata.follow_up_questions || [],
    retrievedChunks: [],
    searchMode: "vector",
    timestamp: "now",
  };
  return renderToStaticMarkup(createElement(ChatMessageItem, { msg, onShowSources() {}, onFollowUp() {} }));
}
const withMeta = (json: string) => render(`The answer.\n<metadata>${json}</metadata>`);

describe("malformed model metadata never breaks a message", () => {
  it.each([
    '{"key_entities":"pgvector"}',
    '{"key_entities":[{"name":"a"}]}',
    '{"follow_up_questions":"why?"}',
    '{"follow_up_questions":[{"q":"why?"}]}',
    '{"confidence":{"level":"high"}}',
    '{"sources_used":5}',
    "null",
    "[]",
    '"text"',
    "7",
    "{broken",
  ])("%s", (json) => {
    expect(withMeta(json)).toContain("The answer.");
  });

  it("keeps the valid entries and drops the rest", () => {
    const html = withMeta('{"confidence":"HIGH","key_entities":["RRF",{"x":1},3,""],"follow_up_questions":["Why?"]}');
    expect(html).toContain("RRF");
    expect(html).toContain("Why?");
    expect(html).toContain(">high<");
    expect(html).not.toContain("[object Object]");
  });
});

it("questions, answers, entities and follow-ups take the direction of their own text", () => {
  const html = withMeta('{"key_entities":["نمو"],"follow_up_questions":["لماذا؟"]}');
  expect(html).toMatch(/<p dir="auto"[^>]*><span>The answer/);
  expect(html).toMatch(/<span dir="auto"[^>]*>نمو/);
  expect(html).toMatch(/<button dir="auto"[^>]*>→ لماذا؟/);
  const question = { role: "user", text: "ما هو النمو؟", timestamp: "" } as ChatMessage;
  expect(renderToStaticMarkup(createElement(ChatMessageItem, { msg: question, onShowSources() {}, onFollowUp() {} }))).toMatch(/<p dir="auto"[^>]*>ما/);
});

describe("MessageBoundary", () => {
  it("shows a notice in place of a message that fails to render", () => {
    const boundary = new MessageBoundary({ msg: { role: "user", text: "x", timestamp: "" }, children: "child" });
    expect(boundary.render()).toBe("child");
    boundary.state = MessageBoundary.getDerivedStateFromError();
    expect(renderToStaticMarkup(createElement("div", null, boundary.render()))).toContain("could not be displayed");
  });
});

/** The renderer is the control here: it has no element for a link, an image or HTML (ARCHITECTURE D8.4). */
it("model output never becomes markup, a link or a remote load", () => {
  const html = render(
    [
      "<script>alert(1)</script><img src=x onerror=alert(1)>",
      "![p](https://evil.test/?q=secret) [click](javascript:alert(1)) <a href='data:text/html,x'>y</a>",
      '<link rel="prefetch" href="https://evil.test">',
    ].join("\n") +
      '<metadata>{"key_entities":["<img src=https://evil.test/a>"],"follow_up_questions":["[x](javascript:alert(1))"]}</metadata>'
  );
  const tags = html.match(/<[^>]*>/g)!.join("");
  expect(tags).not.toMatch(/<(script|img|a|link|iframe|svg|object|embed|form)\b/i);
  expect(tags).not.toMatch(/\s(href|src|srcset|action|on\w+)=|url\(/i);
  expect(html).toContain("&lt;script&gt;");
});

describe("nor through any construct of the Markdown subset", () => {
  const attacks = [
    "<script>alert(1)</script>",
    "<img src=x onerror=alert(1)>",
    "<a href='javascript:alert(1)'>x</a>",
    '"><iframe src=https://evil.test>',
    '" onmouseover="alert(1)" style="background:url(https://evil.test)',
    "![p](https://evil.test/?q=secret)",
    "[click](javascript:alert(1))",
    "[click][1]",
    "<https://evil.test>",
    "https://evil.test/?q=secret",
    "[Source 1](https://evil.test)",
    "data:text/html,<svg onload=alert(1)>",
  ];
  const constructs: Record<string, (x: string) => string> = {
    paragraph: (x) => x,
    bold: (x) => `**${x}**`,
    italic: (x) => `*${x}*`,
    underscore: (x) => `_${x}_`,
    "inline code": (x) => `\`${x}\``,
    "fenced code": (x) => `\`\`\`\n${x}\n\`\`\``,
    "fence label": (x) => `\`\`\`${x}\ncode\n\`\`\``,
    heading: (x) => `# ${x}`,
    bullet: (x) => `- ${x}`,
    "numbered item": (x) => `1. a\n   ${x}`,
    "table head": (x) => `| ${x} | b |\n|---|---|\n| c | d |`,
    "table cell": (x) => `| a | b |\n|---|---|\n| **${x}** | d |`,
    "link definition": (x) => `[1]: ${x}`,
  };
  const ELEMENTS = /^<\/?(div|span|p|h3|h4|ul|ol|li|strong|em|code|pre|table|thead|tbody|tr|th|td|button)[\s>]/;

  it.each(Object.entries(constructs))("%s", (_name, wrap) => {
    for (const attack of attacks) {
      for (const streaming of [false, true]) {
        const text = wrap(attack);
        const out = streaming
          ? renderToStaticMarkup(createElement(ChatMessageItem, { msg: { id: "m", role: "assistant", streaming: true, streamText: text, timestamp: "" } as ChatMessage, onShowSources() {}, onFollowUp() {} }))
          : render(text);
        const tags = out.match(/<[^>]*>/g)!;
        for (const tag of tags) expect(tag, text).toMatch(ELEMENTS);
        expect(tags.join(""), text).not.toMatch(/evil|javascript|data:|url\(|\s(href|src|srcset|action|on\w+)=/i);
        // Still there to read, as text.
        if (attack.includes("evil")) expect(out.replace(/<[^>]*>/g, ""), text).toContain("evil.test");
      }
    }
  });
});

describe("an answer the user stopped", () => {
  const draft = { id: "m", streamText: "Half an ans", searchMode: "vector", timestamp: "now" } as const;
  const chunks = [{ id: "c1", content: "x" }] as FinalMessage["retrievedChunks"];
  const html = (msg: FinalMessage) => renderToStaticMarkup(createElement(ChatMessageItem, { msg, onShowSources() {}, onFollowUp() {} }));

  it("keeps the text, its sources and the agent steps, and says it was stopped", () => {
    const out = html(stoppedMessage({ ...draft, agentSteps: ["Searched"] }, chunks));
    expect(out).toContain("Half an ans");
    expect(out).toContain("Open sources (1)");
    expect(out).toContain("Searched");
    expect(out).toContain("You stopped this answer");
    expect(out).not.toContain("interrupted");
  });

  it("claims no confidence: the model never gave one", () => {
    expect(html(stoppedMessage(draft, chunks))).not.toMatch(/>(high|medium|low)</);
  });

  it("says so when nothing had been written yet", () => {
    expect(html(stoppedMessage({ ...draft, streamText: "" }, []))).toContain("You stopped this answer before it began");
  });
});
