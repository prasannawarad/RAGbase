import { describe, expect, it } from "vitest";
import { buildJudgePrompt, parseJudgment } from "@/lib/evalJudge";

const scores = { faithfulness: 0.5, answer_relevancy: 1, context_relevance: 0.2, correctness: 0.7, reasoning: "r" };

describe("parseJudgment", () => {
  it("reads valid scores, also inside a fence or prose", () => {
    const json = JSON.stringify(scores);
    for (const raw of [json, `\`\`\`json\n${json}\n\`\`\``, `Here you go: ${json} Done.`]) expect(parseJudgment(raw, true)).toEqual(scores);
    expect(parseJudgment(JSON.stringify({ ...scores, faithfulness: 0 }), true)?.faithfulness).toBe(0);
  });

  it.each([undefined, null, "0.9", "high", -1, 1.5, 85, [1]])("a score of %j is no judgment, never a zero", (bad) => {
    for (const key of ["faithfulness", "answer_relevancy", "context_relevance", "correctness"]) {
      expect(parseJudgment(JSON.stringify({ ...scores, [key]: bad }), true), key).toBeNull();
    }
  });

  it("correctness counts only with a reference answer", () => {
    expect(parseJudgment(JSON.stringify({ ...scores, correctness: null }), false)).toEqual({ ...scores, correctness: null });
    expect(parseJudgment(JSON.stringify(scores), false)?.correctness).toBeNull();
  });

  it.each(["", "{}", "[]", "null", "sorry", '{"faithfulness": <number>}', "}{"])("%j is no judgment", (raw) => {
    expect(parseJudgment(raw, true)).toBeNull();
  });
});

describe("buildJudgePrompt", () => {
  const input = { question: "Q?", context: "CTX", answer: "ANS", reference: "REF" };
  it("shows no score a model could copy", () => {
    for (const reference of ["REF", undefined]) {
      const template = buildJudgePrompt({ ...input, reference }).system.split("\n").find((l) => l.startsWith('{"faithfulness"'))!;
      expect(template).not.toMatch(/\d/);
      expect(parseJudgment(template, false)).toBeNull();
    }
  });

  it("asks for separate scores and partial credit, and judges the context without the answer", () => {
    const { system } = buildJudgePrompt(input);
    expect(system).toContain("separately");
    expect(system).toContain("partial credit");
    expect(system.split("\n").find((l) => l.startsWith("- context_relevance"))).toContain("not at the answer");
  });

  it("keeps everything it judges out of the instructions", () => {
    const { system, user } = buildJudgePrompt(input, true);
    for (const text of ["Q?", "CTX", "ANS", "REF"]) expect(system).not.toContain(text);
    expect(user).toMatch(/ASSISTANT ANSWER:\n<untrusted-\w+>\nANS/);
    expect(user).toContain("plain number between 0 and 1");
  });
});
