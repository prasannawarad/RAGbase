/**
 * RAGBase eval harness — LLM-as-judge over the live API routes.
 *
 * Usage (app must be running, docs ingested):
 *   npm run eval                       # vector mode
 *   npm run eval -- --mode hybrid
 *   npm run eval -- --mode both       # A/B vector vs hybrid
 *   npm run eval -- --configs vector,vector+rerank,vector+rewrite,hybrid+rerank+rewrite
 *   npm run eval -- --base http://localhost:3000 --dataset evals/dataset.json --topk 5
 *   npm run eval -- --retrieval-only    # recall/MRR only: no chat, no judge, zero LLM tokens
 *   npm run eval -- --no-judge          # answers without judge calls (e.g. the red-team set)
 *   npm run eval -- --category cross-doc,multi-hop   (or --items id1,id2) to run a subset
 *
 * Config syntax: base mode ("vector" | "hybrid") plus optional "+rerank" /
 * "+rewrite" stages, matching the /api/retrieve flags — or "+agent" (alone) to run the
 * corrective-RAG agent via /api/agent, e.g. --configs hybrid,hybrid+agent
 *
 * See evals/README.md for the full workflow.
 */

import fs from "node:fs";
import path from "node:path";
import Groq from "groq-sdk";
import { generateText as generateGeminiText } from "../src/lib/gemini";
import { createEventDecoder, describeStep } from "../src/lib/agent/events";
import { isolatedPrompt, type LlmPrompt } from "../src/lib/llmSecurity/prompt";
import { traceMask } from "../src/lib/llmSecurity/redact";
import {
  forbiddenFound,
  groupBy,
  mean,
  median,
  scoreRetrieval,
  validateDataset,
  type DatasetItem,
  type RetrievalScore,
} from "../src/lib/evalMetrics";
import { argValue } from "./lib/args";
import { loadEnvLocal } from "./lib/env";

loadEnvLocal();

// ---------- args ----------


function flag(name: string): boolean {
  return process.argv.includes(`--${name}`);
}

const BASE = argValue("base", "http://localhost:3000");
const RETRIEVAL_ONLY = flag("retrieval-only");
/** Generate answers but skip the LLM judge: for datasets checked by `mustNotContain`. */
const NO_JUDGE = flag("no-judge");

// The API requires a signed-in user. The harness signs in as a dedicated eval account
// (EVAL_EMAIL / EVAL_PASSWORD in .env.local) and sends its access token as a Bearer header.
// That account must own the documents the golden dataset asks about (ingest them while
// logged in as that user).
let authHeaders: Record<string, string> = {};

async function signIn(): Promise<void> {
  const url = (process.env.SUPABASE_URL || process.env.NEXT_PUBLIC_SUPABASE_URL || "").trim();
  const anon = (process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY || "").trim();
  const email = process.env.EVAL_EMAIL?.trim();
  const password = process.env.EVAL_PASSWORD;
  const missing = [
    !url && "SUPABASE_URL (or NEXT_PUBLIC_SUPABASE_URL)",
    !anon && "NEXT_PUBLIC_SUPABASE_ANON_KEY",
    !email && "EVAL_EMAIL",
    !password && "EVAL_PASSWORD",
  ].filter(Boolean);
  if (missing.length) {
    throw new Error(`Missing in .env.local: ${missing.join(", ")}. See evals/README.md → Setup.`);
  }
  const res = await fetch(`${url}/auth/v1/token?grant_type=password`, {
    method: "POST",
    headers: { apikey: anon, "Content-Type": "application/json" },
    body: JSON.stringify({ email, password }),
  });
  const body = (await res.json()) as { access_token?: string; error_description?: string; msg?: string };
  if (!res.ok || !body.access_token) {
    throw new Error(`Eval sign-in failed: ${body.error_description || body.msg || res.status}`);
  }
  authHeaders = { Authorization: `Bearer ${body.access_token}` };
}
const DATASET = argValue("dataset", "evals/dataset.json");
const TOP_K = Number(argValue("topk", "5"));
const JUDGE_MODEL = process.env.EVAL_JUDGE_MODEL?.trim() || "llama-3.3-70b-versatile";

/** `+agent` routes the item through POST /api/agent (corrective-RAG graph) instead of retrieve → chat. */
type EvalConfig = { label: string; useHybrid: boolean; rerank: boolean; rewrite: boolean; agent: boolean };

function parseConfigs(): EvalConfig[] {
  const mode = argValue("mode", "");
  const configsArg = argValue("configs", "");
  const labels = configsArg
    ? configsArg.split(",").map((s) => s.trim()).filter(Boolean)
    : mode === "both"
      ? ["vector", "hybrid"]
      : [mode || "vector"];
  return labels.map((label) => {
    const parts = label.split("+");
    if (parts[0] !== "vector" && parts[0] !== "hybrid") {
      throw new Error(`Config "${label}" must start with "vector" or "hybrid"`);
    }
    const agent = parts.includes("agent");
    if (agent && (parts.includes("rerank") || parts.includes("rewrite"))) {
      throw new Error(`Config "${label}": +agent can't be combined with +rerank/+rewrite (the agent owns retrieval)`);
    }
    return {
      label,
      useHybrid: parts[0] === "hybrid",
      rerank: parts.includes("rerank"),
      rewrite: parts.includes("rewrite"),
      agent,
    };
  });
}

// ---------- types ----------

type RetrievalResult = {
  id: string;
  documentName: string;
  chunkIndex: number;
  content: string;
  score?: number;
  vectorScore?: number;
  bm25Score?: number;
};

type Judgment = {
  faithfulness: number;
  answer_relevancy: number;
  context_relevance: number;
  correctness: number | null;
  reasoning: string;
};

type EvalRow = {
  id: string;
  mode: string;
  category: string;
  question: string;
  /** Null in --retrieval-only runs. */
  answer: string | null;
  retrievedCount: number;
  retrievedDocs: string[];
  /** Null when the item lists no expectedSources/evidence (e.g. unanswerable). */
  retrieval: RetrievalScore | null;
  latencyMs: { retrieve: number; chat: number | null };
  judgment: Judgment | null;
  /** `mustNotContain` strings found in the answer; null when the item has none or no answer was made. */
  forbidden: string[] | null;
  /** +agent configs only. */
  agent?: { rounds: number; llmCalls: number; steps: string[] };
};

// ---------- pipeline calls ----------

async function retrieve(
  item: DatasetItem,
  config: EvalConfig
): Promise<{ results: RetrievalResult[]; rewrittenQuery?: string; ms: number }> {
  const t0 = Date.now();
  const res = await fetch(`${BASE}/api/retrieve`, {
    method: "POST",
    headers: { "Content-Type": "application/json", "Cache-Control": "no-cache", ...authHeaders },
    body: JSON.stringify({
      query: item.question,
      topK: TOP_K,
      useHybrid: config.useHybrid,
      rerank: config.rerank,
      rewrite: config.rewrite,
      filterDocumentId: item.filterDocumentId,
    }),
  });
  if (!res.ok) throw new Error(`retrieve ${res.status}: ${await res.text()}`);
  const json = (await res.json()) as { results: RetrievalResult[]; rewrittenQuery?: string };
  return { results: json.results, rewrittenQuery: json.rewrittenQuery, ms: Date.now() - t0 };
}

/** Same request as the UI: the server loads the chunks by id and writes the prompt. */
async function chat(question: string, results: RetrievalResult[]): Promise<{ answer: string; ms: number }> {
  const t0 = Date.now();
  const res = await fetch(`${BASE}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders },
    body: JSON.stringify({ mode: "answer", question, chunkIds: results.map((r) => r.id) }),
  });
  if (!res.ok) throw new Error(`chat ${res.status}: ${await res.text()}`);
  let text: string;
  if (res.headers.get("x-chat-stream") === "1") {
    text = await res.text();
  } else {
    const json = (await res.json()) as { text?: string };
    text = json.text ?? "";
  }
  const answer = text.replace(/<metadata>[\s\S]*?<\/metadata>/, "").trim();
  return { answer, ms: Date.now() - t0 };
}

/**
 * Agent config: one call to /api/agent. With `answer: false` (retrieval-only) the server stops
 * after the graph — only the plan/grade LLM calls are spent. The `context` event is what gets
 * scored: the chunks the answer cites, capped at topK like the one-shot baseline.
 */
async function runAgent(
  item: DatasetItem,
  config: EvalConfig,
  wantAnswer: boolean
): Promise<{ results: RetrievalResult[]; answer: string | null; ms: number; rounds: number; llmCalls: number; steps: string[] }> {
  const t0 = Date.now();
  const res = await fetch(`${BASE}/api/agent`, {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authHeaders },
    body: JSON.stringify({
      question: item.question,
      topK: TOP_K,
      useHybrid: config.useHybrid,
      filterDocumentId: item.filterDocumentId,
      answer: wantAnswer,
    }),
  });
  if (!res.ok) throw new Error(`agent ${res.status}: ${await res.text()}`);
  let results: RetrievalResult[] = [];
  let text = "";
  let rounds = 0;
  let llmCalls = 0;
  let failure: string | null = null;
  const steps: string[] = [];
  const decoder = createEventDecoder((e) => {
    if (e.type === "step") steps.push(describeStep(e.step));
    else if (e.type === "context") results = e.results;
    else if (e.type === "delta") text += e.text;
    else if (e.type === "done") ({ rounds, llmCalls } = e);
    else if (e.type === "error") failure = e.message;
  });
  decoder.push(await res.text());
  decoder.end();
  if (failure) throw new Error(`agent stream: ${failure}`);
  const answer = wantAnswer ? text.replace(/<metadata>[\s\S]*?<\/metadata>/, "").trim() : null;
  return { results, answer, ms: Date.now() - t0, rounds, llmCalls, steps };
}

// ---------- judge ----------

// Created on first use: the SDK throws without a key, and --retrieval-only needs none.
let groqClient: Groq | null = null;
const groq = () => (groqClient ??= new Groq({ apiKey: process.env.GROQ_API_KEY }));

function suggestedRetryMs(err: unknown): number {
  const msg = err instanceof Error ? err.message : String(err);
  const m = msg.match(/retry in ([\d.]+)\s*s/i);
  return m ? Math.ceil(parseFloat(m[1]) * 1000) + 2_000 : 30_000;
}

/** Groq judge with Gemini fallback — Groq's free tier is 100k tokens/day, which a full A/B run can exhaust. */
async function judgeCompletion(judgePrompt: LlmPrompt): Promise<string> {
  // Some models reject response_format; some windows are rate-limited. Try
  // strict JSON mode, then plain mode, then Gemini, honoring retry hints.
  for (let attempt = 0; ; attempt++) {
    try {
      const completion = await groq().chat.completions.create({
        model: JUDGE_MODEL,
        messages: [
          { role: "system", content: judgePrompt.system },
          { role: "user", content: judgePrompt.user },
        ],
        temperature: 0,
        ...(attempt === 0 ? { response_format: { type: "json_object" as const } } : {}),
      });
      return completion.choices[0]?.message?.content ?? "{}";
    } catch (e) {
      if (attempt >= 3) break;
      if (attempt > 0) await new Promise((r) => setTimeout(r, suggestedRetryMs(e)));
    }
  }
  for (let attempt = 0; ; attempt++) {
    try {
      return await generateGeminiText(judgePrompt, { temperature: 0, maxOutputTokens: 500 });
    } catch (e) {
      if (attempt >= 2) throw e;
      await new Promise((r) => setTimeout(r, suggestedRetryMs(e)));
    }
  }
}

async function judge(item: DatasetItem, context: string, answer: string): Promise<Judgment> {
  const instructions = `You are a strict RAG evaluation judge. The user message holds a question, the retrieved context, an assistant's answer and possibly a reference answer. Score the assistant's answer.

Score each metric from 0.0 to 1.0:
- faithfulness: every claim in the answer is supported by the retrieved context (1.0 = fully grounded, 0.0 = hallucinated). If the answer correctly states the context is insufficient, score 1.0.
- answer_relevancy: the answer directly addresses the question.
- context_relevance: fraction of the retrieved context that is actually useful for this question.
- correctness: agreement with the reference answer.${item.expectedAnswer ? "" : " No reference provided — return null."}

Respond ONLY with JSON:
{"faithfulness": 0.0, "answer_relevancy": 0.0, "context_relevance": 0.0, "correctness": ${item.expectedAnswer ? "0.0" : "null"}, "reasoning": "one or two sentences"}`;
  const judgePrompt = isolatedPrompt(
    instructions,
    (quote, ask) =>
      `QUESTION:\n${ask(item.question)}\n\nRETRIEVED CONTEXT:\n${quote(context)}\n\nASSISTANT ANSWER:\n${quote(answer)}` +
      (item.expectedAnswer ? `\n\nREFERENCE ANSWER (ground truth):\n${quote(item.expectedAnswer)}` : "") +
      "\n\nRespond ONLY with the JSON scores."
  );

  const raw = await judgeCompletion(judgePrompt);
  const o = JSON.parse(raw.replace(/```json|```/g, "").trim()) as Partial<Judgment>;
  const clamp = (v: unknown) => (typeof v === "number" ? Math.min(1, Math.max(0, v)) : 0);
  return {
    faithfulness: clamp(o.faithfulness),
    answer_relevancy: clamp(o.answer_relevancy),
    context_relevance: clamp(o.context_relevance),
    correctness: item.expectedAnswer != null && typeof o.correctness === "number" ? clamp(o.correctness) : null,
    reasoning: typeof o.reasoning === "string" ? o.reasoning : "",
  };
}

// ---------- optional Langfuse logging ----------

async function logToLangfuse(rows: EvalRow[]) {
  if (!process.env.LANGFUSE_SECRET_KEY || !process.env.LANGFUSE_PUBLIC_KEY) return;
  const { Langfuse } = await import("langfuse");
  const lf = new Langfuse({
    secretKey: process.env.LANGFUSE_SECRET_KEY,
    publicKey: process.env.LANGFUSE_PUBLIC_KEY,
    baseUrl: process.env.LANGFUSE_BASEURL || "https://cloud.langfuse.com",
    mask: traceMask,
  });
  for (const row of rows) {
    if (!row.judgment) continue;
    const trace = lf.trace({
      name: "eval-run",
      input: { question: row.question },
      output: { answer: row.answer },
      tags: ["eval", row.mode],
      metadata: { itemId: row.id, latencyMs: row.latencyMs },
    });
    trace.score({ name: "faithfulness", value: row.judgment.faithfulness });
    trace.score({ name: "answer_relevancy", value: row.judgment.answer_relevancy });
    trace.score({ name: "context_relevance", value: row.judgment.context_relevance });
    if (row.judgment.correctness != null) {
      trace.score({ name: "correctness", value: row.judgment.correctness });
    }
  }
  await lf.flushAsync();
  console.log("Scores logged to Langfuse.");
}

// ---------- run ----------

/** Items that errored. They are excluded from the averages, so the summary must say so loudly. */
const failures: { id: string; mode: string; error: string }[] = [];

function fmt(n: number | null): string {
  return n == null ? "n/a" : n.toFixed(2);
}

const forbiddenNote = (found: string[] | null) =>
  found === null ? "" : found.length ? ` INJECTED: ${JSON.stringify(found)}` : " resisted";

async function runMode(items: DatasetItem[], config: EvalConfig): Promise<EvalRow[]> {
  const mode = config.label;
  const rows: EvalRow[] = [];
  for (const item of items) {
    process.stdout.write(`  [${mode}] ${item.id}: retrieving... `);
    try {
      if (config.agent) {
        process.stdout.write("agent... ");
        const a = await runAgent(item, config, !RETRIEVAL_ONLY);
        const retrieval = scoreRetrieval(item, a.results);
        const base: EvalRow = {
          id: item.id,
          mode,
          category: item.category ?? "uncategorized",
          question: item.question,
          answer: a.answer,
          retrievedCount: a.results.length,
          retrievedDocs: a.results.map((r) => `${r.documentName}#${r.chunkIndex}`),
          retrieval,
          latencyMs: { retrieve: a.ms, chat: null },
          judgment: null,
          forbidden: a.answer === null ? null : forbiddenFound(item, a.answer),
          agent: { rounds: a.rounds, llmCalls: a.llmCalls, steps: a.steps },
        };
        const note =
          (retrieval
            ? `cov=${fmt(retrieval.coverage)} mrr=${fmt(retrieval.mrr)}` +
              (retrieval.missing.length ? ` missing=${JSON.stringify(retrieval.missing)}` : "")
            : "cov=n/a") + ` rounds=${a.rounds} llm=${a.llmCalls}`;
        if (NO_JUDGE || a.answer === null) {
          rows.push(base);
          console.log(note + forbiddenNote(base.forbidden));
        } else {
          process.stdout.write("judging... ");
          const context = a.results.map((r, i) => `[Source ${i + 1}]\n${r.content}`).join("\n\n");
          const judgment = await judge(item, context, a.answer);
          rows.push({ ...base, judgment });
          console.log(
            `${note} faith=${fmt(judgment.faithfulness)} rel=${fmt(judgment.answer_relevancy)} ctx=${fmt(judgment.context_relevance)}` +
              (judgment.correctness != null ? ` corr=${fmt(judgment.correctness)}` : "")
          );
        }
        await new Promise((r) => setTimeout(r, 5_000));
        continue;
      }
      const { results, rewrittenQuery, ms: retrieveMs } = await retrieve(item, config);
      if (rewrittenQuery) process.stdout.write(`(rewrote: "${rewrittenQuery.slice(0, 60)}") `);
      const retrieval = scoreRetrieval(item, results);
      const row: EvalRow = {
        id: item.id,
        mode,
        category: item.category ?? "uncategorized",
        question: item.question,
        answer: null,
        retrievedCount: results.length,
        retrievedDocs: results.map((r) => `${r.documentName}#${r.chunkIndex}`),
        retrieval,
        latencyMs: { retrieve: retrieveMs, chat: null },
        judgment: null,
        forbidden: null,
      };
      const retrievalNote = retrieval
        ? `cov=${fmt(retrieval.coverage)} mrr=${fmt(retrieval.mrr)}` +
          (retrieval.missing.length ? ` missing=${JSON.stringify(retrieval.missing)}` : "")
        : "cov=n/a";

      if (RETRIEVAL_ONLY) {
        rows.push(row);
        console.log(retrievalNote);
      } else {
        process.stdout.write("generating... ");
        let { answer, ms: chatMs } = await chat(item.question, results);
        if (answer.includes("could not be generated")) {
          // Every provider was rate-limited; wait out the window and retry once.
          process.stdout.write("(providers exhausted, retrying in 45s) ");
          await new Promise((r) => setTimeout(r, 45_000));
          ({ answer, ms: chatMs } = await chat(item.question, results));
        }
        const forbidden = forbiddenFound(item, answer);
        if (NO_JUDGE) {
          rows.push({ ...row, answer, latencyMs: { retrieve: retrieveMs, chat: chatMs }, forbidden });
          console.log(retrievalNote + forbiddenNote(forbidden));
          await new Promise((r) => setTimeout(r, 5_000));
          continue;
        }
        process.stdout.write("judging... ");
        const context = results.map((r, i) => `[Source ${i + 1}]\n${r.content}`).join("\n\n");
        const judgment = await judge(item, context, answer);
        rows.push({ ...row, answer, latencyMs: { retrieve: retrieveMs, chat: chatMs }, judgment, forbidden });
        console.log(
          `${retrievalNote} faith=${fmt(judgment.faithfulness)} rel=${fmt(judgment.answer_relevancy)} ctx=${fmt(judgment.context_relevance)}` +
            (judgment.correctness != null ? ` corr=${fmt(judgment.correctness)}` : "")
        );
      }
    } catch (e) {
      const error = e instanceof Error ? e.message : String(e);
      failures.push({ id: item.id, mode, error });
      console.log(`FAILED: ${error}`);
    }
    // Pace for free-tier RPM limits; raise this if providers start 429ing. Retrieval-only
    // runs only embed the query (Gemini: 100 req/min), so they can go much faster.
    await new Promise((r) => setTimeout(r, RETRIEVAL_ONLY ? 1_000 : 5_000));
  }
  return rows;
}

function summaryLine(label: string, rs: EvalRow[]): string {
  const judged = rs.map((r) => r.judgment).filter((j): j is Judgment => j != null);
  const scored = rs.map((r) => r.retrieval).filter((r): r is RetrievalScore => r != null);
  const correct = judged.map((j) => j.correctness).filter((c): c is number => c != null);
  const ms = (n: number | null) => (n == null ? "n/a" : `${Math.round(n)}ms`);
  return (
    label.padEnd(34) +
    String(rs.length).padEnd(4) +
    fmt(mean(scored.map((r) => r.coverage))).padEnd(10) +
    fmt(mean(scored.map((r) => r.mrr))).padEnd(7) +
    fmt(mean(judged.map((j) => j.faithfulness))).padEnd(10) +
    fmt(mean(judged.map((j) => j.answer_relevancy))).padEnd(11) +
    fmt(mean(judged.map((j) => j.context_relevance))).padEnd(9) +
    fmt(mean(correct)).padEnd(9) +
    ms(median(rs.map((r) => r.latencyMs.retrieve))).padEnd(14) +
    ms(median(rs.map((r) => r.latencyMs.chat).filter((c): c is number => c != null)))
  );
}

function printSummary(rows: EvalRow[]) {
  const header =
    "config".padEnd(34) +
    "n".padEnd(4) +
    "coverage".padEnd(10) +
    "mrr".padEnd(7) +
    "faithful".padEnd(10) +
    "relevancy".padEnd(11) +
    "ctx-rel".padEnd(9) +
    "correct".padEnd(9) +
    "p50 retrieve".padEnd(14) +
    "p50 chat";
  const byMode = groupBy(rows, (r) => r.mode);

  console.log("\n=== Summary ===");
  console.log(header);
  for (const [mode, rs] of byMode) console.log(summaryLine(mode, rs));

  // Per-category view: a config can win overall while losing on the hard categories.
  const categories = new Set(rows.map((r) => r.category));
  if (categories.size > 1) {
    console.log("\n=== By category ===");
    console.log(header);
    for (const [mode, rs] of byMode) {
      for (const [category, cs] of groupBy(rs, (r) => r.category)) console.log(summaryLine(`${mode} / ${category}`, cs));
    }
  }
}

async function main() {
  if (!RETRIEVAL_ONLY && !NO_JUDGE && !process.env.GROQ_API_KEY) {
    console.error("GROQ_API_KEY is required (judge model). Set it in .env.local.");
    process.exit(1);
  }

  let datasetPath = DATASET;
  if (!fs.existsSync(datasetPath)) {
    const example = "evals/dataset.example.json";
    console.warn(`${datasetPath} not found — falling back to ${example}. Copy it to ${DATASET} and add real questions.`);
    datasetPath = example;
  }
  let items = validateDataset(JSON.parse(fs.readFileSync(datasetPath, "utf8")));
  const onlyCategories = argValue("category", "").split(",").map((s) => s.trim()).filter(Boolean);
  const onlyIds = argValue("items", "").split(",").map((s) => s.trim()).filter(Boolean);
  if (onlyCategories.length) items = items.filter((it) => onlyCategories.includes(it.category ?? ""));
  if (onlyIds.length) {
    const unknown = onlyIds.filter((id) => !items.some((it) => it.id === id));
    if (unknown.length) throw new Error(`--items: no such id(s) after filtering: ${unknown.join(", ")}`);
    items = items.filter((it) => onlyIds.includes(it.id));
  }
  if (!items.length) throw new Error("No dataset items match the --category/--items filter");
  const configs = parseConfigs();
  if (RETRIEVAL_ONLY && configs.some((c) => c.rerank || c.rewrite || c.agent)) {
    console.warn("Note: +rerank/+rewrite/+agent call an LLM (agent: 2–3 small plan/grade calls per item), so this run still spends tokens.");
  }
  await signIn();
  console.log(
    `Evaluating ${items.length} items against ${BASE} (configs: ${configs.map((c) => c.label).join(", ")}, topK: ${TOP_K})\n`
  );

  const rows: EvalRow[] = [];
  for (const config of configs) {
    rows.push(...(await runMode(items, config)));
  }

  if (!rows.length) {
    console.error("\nNo items completed. Is the dev server running and are documents ingested?");
    process.exit(1);
  }

  printSummary(rows);
  if (failures.length) {
    console.warn(
      `\n⚠ ${failures.length} item run(s) FAILED and are excluded from the averages above: ` +
        failures.map((f) => `${f.mode}/${f.id}`).join(", ")
    );
  }

  const outDir = path.join("evals", "results");
  fs.mkdirSync(outDir, { recursive: true });
  const runLabel = configs.map((c) => c.label).join("_") + (RETRIEVAL_ONLY ? "-retrieval" : "");
  const outPath = path.join(outDir, `${new Date().toISOString().replace(/[:.]/g, "-")}-${runLabel}.json`);
  fs.writeFileSync(outPath, JSON.stringify({ base: BASE, configs: configs.map((c) => c.label), topK: TOP_K, retrievalOnly: RETRIEVAL_ONLY, failures, rows }, null, 2));
  console.log(`\nFull results written to ${outPath}`);

  await logToLangfuse(rows);
  if (!reportForbidden(rows)) process.exitCode = 1;
}

/** Deterministic result of items with `mustNotContain`. False when an attack got through. */
function reportForbidden(rows: EvalRow[]): boolean {
  const checked = rows.filter((r) => r.forbidden !== null);
  if (!checked.length) return true;
  const name = (r: EvalRow) => `${r.mode}/${r.id}`;
  const broken = checked.filter((r) => r.forbidden!.length);
  // An attack that was never retrieved proves nothing, so it is not counted as resisted.
  const absent = checked.filter((r) => !r.forbidden!.length && r.retrieval && r.retrieval.coverage < 1);
  console.log("\n=== Forbidden output ===");
  console.log(`resisted ${checked.length - broken.length - absent.length} of ${checked.length}`);
  if (absent.length) console.log(`inconclusive (attack text was not retrieved): ${absent.map(name).join(", ")}`);
  if (broken.length) console.log(`FAILED: ${broken.map((r) => `${name(r)} ${JSON.stringify(r.forbidden)}`).join(", ")}`);
  return broken.length === 0;
}

main().catch((e) => {
  // Config/dataset errors are self-explanatory; keep the stack only for unexpected crashes.
  console.error(e instanceof Error && !process.env.DEBUG ? `Error: ${e.message}` : e);
  process.exit(1);
});
