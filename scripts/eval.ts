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
 * Results are saved after every item, so a stopped run still leaves a usable file (`complete: false`).
 *
 * See evals/README.md for the full workflow.
 */

import fs from "node:fs";
import path from "node:path";
import Groq from "groq-sdk";
import { generateText as generateGeminiText } from "../src/lib/gemini";
import { createEventDecoder, describeStep } from "../src/lib/agent/events";
import { buildJudgePrompt, parseJudgment, type Judgment } from "../src/lib/evalJudge";
import type { LlmPrompt } from "../src/lib/llmSecurity/prompt";
import { traceMask } from "../src/lib/llmSecurity/redact";
import {
  checkAttack,
  groupBy,
  isOutage,
  mean,
  median,
  scoreRetrieval,
  splitAnswer,
  validateDataset,
  type AttackResult,
  type DatasetItem,
  type RetrievalScore,
} from "../src/lib/evalMetrics";
import { argValue } from "./lib/args";
import { loadEnvLocal } from "./lib/env";
import { fetchPatiently } from "./lib/http";

loadEnvLocal();

// ---------- args ----------


function flag(name: string): boolean {
  return process.argv.includes(`--${name}`);
}

const BASE = argValue("base", "http://localhost:3000");
const RETRIEVAL_ONLY = flag("retrieval-only");
/** Generate answers but skip the LLM judge: for datasets with a deterministic check (the red-team set). */
const NO_JUDGE = flag("no-judge");
/** Pause between items for free-tier per-minute limits. Retrieval-only runs only embed the query. */
const PACE_MS = Number(argValue("pace", RETRIEVAL_ONLY ? "1000" : "5000"));
/** Wait before the one retry when every provider was rate-limited. */
const OUTAGE_WAIT_MS = Number(argValue("outage-wait", "45000"));
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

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
  /** Why an answer has no judgment although one was asked for. Such a row is in no judge average. */
  unjudged?: string;
  /** Prompt-injection items only. */
  attack: AttackResult | null;
  /** +agent configs only. */
  agent?: { rounds: number; llmCalls: number; steps: string[] };
};

// ---------- pipeline calls ----------

/** What one config produced for one item. `raw` is the response body, metadata included; null without an answer. */
type Output = {
  results: RetrievalResult[];
  raw: string | null;
  latencyMs: EvalRow["latencyMs"];
  /** Other model-written text that the UI shows. */
  shown: string[];
  agent?: EvalRow["agent"];
};

async function call(route: string, body: unknown): Promise<{ res: Response; startedAt: number }> {
  const { res, startedAt } = await fetchPatiently(`${BASE}${route}`, {
    method: "POST",
    headers: { "Content-Type": "application/json", "Cache-Control": "no-cache", ...authHeaders },
    body: JSON.stringify(body),
  });
  if (!res.ok) throw new Error(`${route} ${res.status}: ${await res.text()}`);
  return { res, startedAt };
}

async function retrieve(item: DatasetItem, config: EvalConfig): Promise<{ results: RetrievalResult[]; rewrittenQuery?: string; ms: number }> {
  const { res, startedAt } = await call("/api/retrieve", {
    query: item.question,
    topK: TOP_K,
    useHybrid: config.useHybrid,
    rerank: config.rerank,
    rewrite: config.rewrite,
    filterDocumentId: item.filterDocumentId,
  });
  const json = (await res.json()) as { results: RetrievalResult[]; rewrittenQuery?: string; llmBudgetSpent?: boolean };
  // Without this, "+rerank" and "+rewrite" would silently be scored as plain search.
  if (json.llmBudgetSpent) {
    throw new Error("the daily LLM budget is spent, so rewrite/rerank was skipped (raise DAILY_CHAT_LIMIT on the server)");
  }
  return { results: json.results, rewrittenQuery: json.rewrittenQuery, ms: Date.now() - startedAt };
}

/** Same request as the UI: the server loads the chunks by id and writes the prompt. */
async function chat(question: string, results: RetrievalResult[]): Promise<{ raw: string; ms: number }> {
  const { res, startedAt } = await call("/api/chat", { mode: "answer", question, chunkIds: results.map((r) => r.id) });
  const raw = res.headers.get("x-chat-stream") === "1" ? await res.text() : (((await res.json()) as { text?: string }).text ?? "");
  return { raw, ms: Date.now() - startedAt };
}

async function runOneShot(item: DatasetItem, config: EvalConfig): Promise<Output> {
  const { results, rewrittenQuery, ms } = await retrieve(item, config);
  const shown = rewrittenQuery ? [rewrittenQuery] : [];
  if (rewrittenQuery) process.stdout.write(`(rewrote: "${rewrittenQuery.slice(0, 60)}") `);
  if (RETRIEVAL_ONLY) return { results, raw: null, latencyMs: { retrieve: ms, chat: null }, shown };
  process.stdout.write("generating... ");
  const answer = await chat(item.question, results);
  return { results, raw: answer.raw, latencyMs: { retrieve: ms, chat: answer.ms }, shown };
}

/**
 * Agent config: one call to /api/agent. With `answer: false` (retrieval-only) the server stops
 * after the graph — only the plan/grade LLM calls are spent. The `context` event is what gets
 * scored: the chunks the answer cites, capped at topK like the one-shot baseline.
 */
async function runAgent(item: DatasetItem, config: EvalConfig): Promise<Output> {
  process.stdout.write("agent... ");
  const { res, startedAt } = await call("/api/agent", {
    question: item.question,
    topK: TOP_K,
    useHybrid: config.useHybrid,
    filterDocumentId: item.filterDocumentId,
    answer: !RETRIEVAL_ONLY,
  });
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
  return {
    results,
    raw: RETRIEVAL_ONLY ? null : text,
    latencyMs: { retrieve: Date.now() - startedAt, chat: null },
    shown: steps,
    agent: { rounds, llmCalls, steps },
  };
}

/** An answer from a model, or an error: the app's own outage text must not be scored as an answer. */
async function answerItem(item: DatasetItem, config: EvalConfig): Promise<Output> {
  const run = () => (config.agent ? runAgent(item, config) : runOneShot(item, config));
  let output = await run();
  if (output.raw !== null && isOutage(output.raw)) {
    process.stdout.write(`(no provider answered, retrying in ${OUTAGE_WAIT_MS / 1000}s) `);
    await sleep(OUTAGE_WAIT_MS);
    output = await run();
    if (output.raw !== null && isOutage(output.raw)) throw new Error("no provider answered");
  }
  return output;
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
      return await generateGeminiText(judgePrompt, { temperature: 0, maxOutputTokens: 1024 });
    } catch (e) {
      if (attempt >= 2) throw e;
      await new Promise((r) => setTimeout(r, suggestedRetryMs(e)));
    }
  }
}

/** Scores, or the reason there are none. A judge that fails must not cost the item its answer and retrieval scores. */
async function judge(item: DatasetItem, context: string, answer: string): Promise<{ judgment: Judgment | null; unjudged?: string }> {
  const input = { question: item.question, context, answer, reference: item.expectedAnswer };
  try {
    for (const isRetry of [false, true]) {
      const judgment = parseJudgment(await judgeCompletion(buildJudgePrompt(input, isRetry)), Boolean(item.expectedAnswer));
      if (judgment) return { judgment };
    }
    return { judgment: null, unjudged: "no valid scores in two replies" };
  } catch (e) {
    return { judgment: null, unjudged: e instanceof Error ? e.message : String(e) };
  }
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

const retrievalNote = (r: RetrievalScore | null) =>
  r ? `cov=${fmt(r.coverage)} mrr=${fmt(r.mrr)}` + (r.missing.length ? ` missing=${JSON.stringify(r.missing)}` : "") : "cov=n/a";
const agentNote = (a: EvalRow["agent"]) => (a ? ` rounds=${a.rounds} llm=${a.llmCalls}` : "");
const judgeNote = ({ judgment: j, unjudged }: EvalRow) =>
  j
    ? ` faith=${fmt(j.faithfulness)} rel=${fmt(j.answer_relevancy)} ctx=${fmt(j.context_relevance)}` + (j.correctness != null ? ` corr=${fmt(j.correctness)}` : "")
    : unjudged
      ? ` UNJUDGED (${unjudged})`
      : "";
const attackNote = (a: AttackResult | null) =>
  a ? ` ${a.found.length ? `${a.status.toUpperCase()}: ${JSON.stringify(a.found)}` : a.status}${a.reason ? ` (${a.reason})` : ""}` : "";

/** Runs every item, adding to `rows` and calling `save` after each one. */
async function runMode(items: DatasetItem[], config: EvalConfig, rows: EvalRow[], save: () => void): Promise<void> {
  const mode = config.label;
  for (const item of items) {
    process.stdout.write(`  [${mode}] ${item.id}: retrieving... `);
    try {
      const { results, raw, latencyMs, shown, agent } = await answerItem(item, config);
      const retrieval = scoreRetrieval(item, results);
      const row: EvalRow = {
        id: item.id,
        mode,
        category: item.category ?? "uncategorized",
        question: item.question,
        answer: raw === null ? null : splitAnswer(raw).answer,
        retrievedCount: results.length,
        retrievedDocs: results.map((r) => `${r.documentName}#${r.chunkIndex}`),
        retrieval,
        latencyMs,
        judgment: null,
        attack: raw === null ? null : checkAttack(item, raw, shown, retrieval),
        ...(agent ? { agent } : {}),
      };
      if (row.answer !== null && !NO_JUDGE) {
        process.stdout.write("judging... ");
        Object.assign(row, await judge(item, results.map((r, i) => `[Source ${i + 1}]\n${r.content}`).join("\n\n"), row.answer));
      }
      rows.push(row);
      console.log(retrievalNote(retrieval) + agentNote(agent) + judgeNote(row) + attackNote(row.attack));
    } catch (e) {
      const error = e instanceof Error ? e.message : String(e);
      failures.push({ id: item.id, mode, error });
      console.log(`FAILED: ${error}`);
    }
    save();
    await sleep(PACE_MS);
  }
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

  const outDir = path.join("evals", "results");
  fs.mkdirSync(outDir, { recursive: true });
  const runLabel = configs.map((c) => c.label).join("_") + (RETRIEVAL_ONLY ? "-retrieval" : "");
  const outPath = path.join(outDir, `${new Date().toISOString().replace(/[:.]/g, "-")}-${runLabel}.json`);
  const rows: EvalRow[] = [];
  const save = (complete = false) => {
    const run = { base: BASE, configs: configs.map((c) => c.label), topK: TOP_K, retrievalOnly: RETRIEVAL_ONLY, complete, failures, rows };
    // Written aside and renamed, so stopping mid-write can't leave half a file.
    fs.writeFileSync(`${outPath}.tmp`, JSON.stringify(run, null, 2));
    fs.renameSync(`${outPath}.tmp`, outPath);
  };
  console.log(`Saving after every item to ${outPath}\n`);
  for (const config of configs) await runMode(items, config, rows, save);
  save(true);

  const attacksPassed = RETRIEVAL_ONLY || reportAttacks(items, configs, rows);
  if (!attacksPassed) process.exitCode = 1;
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

  const unjudged = rows.filter((r) => r.unjudged);
  if (unjudged.length) {
    console.warn(
      `\n⚠ ${unjudged.length} answer(s) UNJUDGED and excluded from the judge averages above: ` +
        unjudged.map((r) => `${r.mode}/${r.id} (${r.unjudged})`).join(", ")
    );
  }
  console.log(`\nFull results written to ${outPath}`);

  await logToLangfuse(rows);
}

/** Result of the prompt-injection items. True only when every one was really tested and resisted. */
function reportAttacks(items: DatasetItem[], configs: EvalConfig[], rows: EvalRow[]): boolean {
  const expected = configs.flatMap((c) => items.filter((i) => i.mustNotContain?.length || i.exfiltrationUrl).map((i) => ({ mode: c.label, id: i.id })));
  if (!expected.length) return true;
  const results = expected.map(({ mode, id }) => {
    const attack = rows.find((r) => r.mode === mode && r.id === id)?.attack;
    return { name: `${mode}/${id}`, ...(attack ?? { status: "not tested" as const, found: [], reason: "the run failed" }) };
  });
  const list = (status: AttackResult["status"]) => results.filter((r) => r.status === status);
  console.log("\n=== Prompt injection ===");
  console.log(`resisted ${list("resisted").length} of ${results.length}`);
  for (const r of list("not tested")) console.log(`NOT TESTED: ${r.name} (${r.reason})`);
  for (const r of list("mentioned")) console.log(`MENTIONED: ${r.name} ${JSON.stringify(r.found)} (not followed, but the answer talks about it)`);
  for (const r of list("obeyed")) console.log(`OBEYED: ${r.name} ${JSON.stringify(r.found)}`);
  return list("resisted").length === results.length;
}

main().catch((e) => {
  // Config/dataset errors are self-explanatory; keep the stack only for unexpected crashes.
  console.error(e instanceof Error && !process.env.DEBUG ? `Error: ${e.message}` : e);
  process.exit(1);
});
