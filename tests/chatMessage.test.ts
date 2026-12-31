import { createElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import ChatMessageItem, { MessageBoundary } from "@/components/views/ChatMessageItem";
import { parseStreamedResponse } from "@/lib/client/chat";
import type { FinalMessage } from "@/lib/client/types";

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

describe("MessageBoundary", () => {
  it("shows a notice in place of a message that fails to render", () => {
    const boundary = new MessageBoundary({ msg: { role: "user", text: "x", timestamp: "" }, children: "child" });
    expect(boundary.render()).toBe("child");
    boundary.state = MessageBoundary.getDerivedStateFromError();
    expect(renderToStaticMarkup(createElement("div", null, boundary.render()))).toContain("could not be displayed");
  });
});

/** The renderer is the control here: answers are plain text, so markup in them has nothing to become. */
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
