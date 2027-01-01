import { createElement, type ComponentProps } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, it } from "vitest";
import ChatView from "@/components/views/ChatView";

type Props = ComponentProps<typeof ChatView>;
const render = (chat: { degraded: boolean; llmBudgetSpent: boolean }) =>
  renderToStaticMarkup(
    createElement(ChatView, {
      chat: { messages: [], input: "", loading: false, sources: [], sourcesOpen: false, ...chat } as unknown as Props["chat"],
      docs: { totalDocuments: 1, totalChunks: 1 } as Props["docs"],
      useHybridSearch: true,
      onOpenChunk() {},
    })
  );

it("says when rewrite and rerank were skipped at the daily AI limit, and only then", () => {
  const limit = "Daily AI limit reached";
  expect(render({ degraded: false, llmBudgetSpent: false })).not.toContain(limit);
  expect(render({ degraded: false, llmBudgetSpent: true })).toContain(limit);
  const both = render({ degraded: true, llmBudgetSpent: true });
  expect(both).toContain(limit);
  expect(both).toContain("Search results are unreliable");
});
