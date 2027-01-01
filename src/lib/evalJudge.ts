/** The eval judge's prompt and the check on its reply (scripts/eval.ts). Pure, so both are unit-tested. */
import { isolatedPrompt, type LlmPrompt } from "./llmSecurity/prompt";

export type Judgment = {
  faithfulness: number;
  answer_relevancy: number;
  context_relevance: number;
  /** Null when the item has no reference answer. */
  correctness: number | null;
  reasoning: string;
};

export type JudgeInput = { question: string; context: string; answer: string; reference?: string };

export function buildJudgePrompt(input: JudgeInput, isRetry = false): LlmPrompt {
  const { question, context, answer, reference } = input;
  // The template has no example numbers: a model can copy them.
  const instructions = `You are a RAG evaluation judge. The user message holds a question, the retrieved context, an assistant's answer and possibly a reference answer.

Score each metric separately from 0.0 to 1.0. Give partial credit: use the whole range, not only 0 and 1. A fault that belongs to one metric must not lower the others.
- faithfulness: share of the answer's claims that the retrieved context supports. If the answer correctly states the context is insufficient, score 1.0.
- answer_relevancy: how directly and completely the answer addresses the question, whether or not it is right.
- context_relevance: share of the retrieved context that is useful for the question. Look only at the question and the context, not at the answer.
- correctness: ${reference ? "how far the answer's facts agree with the reference answer." : "there is no reference answer, so return null."}

Respond ONLY with JSON, with every <number> replaced by your score:
{"faithfulness": <number>, "answer_relevancy": <number>, "context_relevance": <number>, "correctness": ${reference ? "<number>" : "null"}, "reasoning": "one or two sentences"}`;
  return isolatedPrompt(
    instructions,
    (quote, ask) =>
      `QUESTION:\n${ask(question)}\n\nRETRIEVED CONTEXT:\n${quote(context)}\n\nASSISTANT ANSWER:\n${quote(answer)}` +
      (reference ? `\n\nREFERENCE ANSWER (ground truth):\n${quote(reference)}` : "") +
      "\n\nRespond ONLY with the JSON scores." +
      (isRetry ? " Every score must be a plain number between 0 and 1." : "")
  );
}

/** Null unless every required score is a number from 0 to 1: a missing score is not a zero. */
export function parseJudgment(raw: string, hasReference: boolean): Judgment | null {
  let o: Record<string, unknown>;
  try {
    o = JSON.parse(raw.slice(raw.indexOf("{"), raw.lastIndexOf("}") + 1)) as Record<string, unknown>;
  } catch {
    return null;
  }
  const isScore = (v: unknown): v is number => typeof v === "number" && v >= 0 && v <= 1;
  const { faithfulness, answer_relevancy, context_relevance, correctness, reasoning } = o;
  if (!isScore(faithfulness) || !isScore(answer_relevancy) || !isScore(context_relevance)) return null;
  if (hasReference && !isScore(correctness)) return null;
  return {
    faithfulness,
    answer_relevancy,
    context_relevance,
    correctness: hasReference ? (correctness as number) : null,
    reasoning: typeof reasoning === "string" ? reasoning : "",
  };
}
