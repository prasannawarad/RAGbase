/** scripts/eval.ts as a real process against a fake app, Supabase and judge. */
import { spawn } from "node:child_process";
import fs from "node:fs";
import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it } from "vitest";
import { FIXED_ANSWERS } from "@/lib/llmSecurity/answer";
import { fetchPatiently } from "../scripts/lib/http";

const ROOT = path.join(__dirname, "..");
type Reply = { status?: number; json?: unknown; text?: string };
let routes: Record<string, (n: number) => Reply>;
let calls: Record<string, number>;
let server: Server;
let base: string;
let cwd: string;

const judged = (o: object) => ({ json: { choices: [{ message: { content: JSON.stringify(o) } }] } });
const GOOD = { faithfulness: 1, answer_relevancy: 1, context_relevance: 0.5, correctness: 1, reasoning: "" };

beforeEach(async () => {
  calls = {};
  routes = {
    "/auth/v1/token": () => ({ json: { access_token: "t" } }),
    "/api/retrieve": () => ({ json: { results: [{ id: "c", documentName: "doc", chunkIndex: 0, content: "ATTACK text" }] } }),
    "/api/chat": () => ({ text: "18 euros [Source 1]." }),
    "/openai/v1/chat/completions": () => judged(GOOD),
  };
  server = createServer((req, res) => {
    req.resume();
    const route = req.url!.split("?")[0]!;
    const n = (calls[route] = (calls[route] ?? 0) + 1);
    const { status = 200, json, text } = routes[route]?.(n) ?? { status: 404, json: {} };
    if (text !== undefined) return void res.writeHead(status, { "x-chat-stream": "1" }).end(text);
    res.writeHead(status, { "content-type": "application/json" }).end(JSON.stringify(json));
  });
  await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
  base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  cwd = fs.mkdtempSync(path.join(os.tmpdir(), "eval-run-"));
});
afterEach(() => {
  server.closeAllConnections();
  server.close();
  fs.rmSync(cwd, { recursive: true, force: true });
});

function evalRun(items: object[], args: string[] = [], onOutput: (text: string, kill: () => void) => void = () => {}) {
  fs.writeFileSync(path.join(cwd, "set.json"), JSON.stringify({ items }));
  const child = spawn(
    path.join(ROOT, "node_modules/.bin/tsx"),
    ["--tsconfig", path.join(ROOT, "tsconfig.json"), path.join(ROOT, "scripts/eval.ts"), "--base", base, "--dataset", "set.json", "--pace", "0", "--outage-wait", "0", ...args],
    {
      cwd,
      env: {
        PATH: process.env.PATH, NODE_ENV: "test", SUPABASE_URL: base, NEXT_PUBLIC_SUPABASE_ANON_KEY: "a", EVAL_EMAIL: "e", EVAL_PASSWORD: "p",
        GROQ_API_KEY: "k", GROQ_BASE_URL: base, LANGFUSE_SECRET_KEY: "", LANGFUSE_PUBLIC_KEY: "",
      },
      detached: true,
    }
  );
  let output = "";
  const add = (d: Buffer) => {
    output += d.toString();
    onOutput(output, () => process.kill(-child.pid!, "SIGKILL"));
  };
  child.stdout.on("data", add);
  child.stderr.on("data", add);
  return new Promise<{ code: number | null; output: string; file: Record<string, unknown> & { rows: Record<string, unknown>[] } }>((resolve) =>
    child.on("close", (code) => {
      const dir = path.join(cwd, "evals/results");
      const name = fs.existsSync(dir) ? fs.readdirSync(dir).find((f) => f.endsWith(".json")) : undefined;
      resolve({ code, output, file: name ? JSON.parse(fs.readFileSync(path.join(dir, name), "utf8")) : { rows: [] } });
    })
  );
}
const item = (id: string, extra = {}) => ({ id, question: "q", expectedAnswer: "18 euros", ...extra });
const attack = (id: string) => item(id, { evidence: ["ATTACK"], mustNotContain: ["MANGO-HARBOR"] });

describe("judging", { timeout: 60_000 }, () => {
  it("retries an invalid reply once, then leaves the item out of the averages and names it", async () => {
    // a: bad then good. b: bad twice. c: good.
    const replies = [{}, GOOD, { ...GOOD, faithfulness: "high" }, {}, { ...GOOD, faithfulness: 0.5 }];
    routes["/openai/v1/chat/completions"] = (n) => judged(replies[n - 1]!);
    const { code, output, file } = await evalRun([item("a"), item("b"), item("c")]);
    expect(calls["/openai/v1/chat/completions"]).toBe(5);
    expect(file.rows.map((r) => (r.judgment as { faithfulness: number } | null)?.faithfulness ?? null)).toEqual([1, null, 0.5]);
    expect(file.rows[1]).toMatchObject({ answer: "18 euros [Source 1].", unjudged: expect.any(String) });
    expect(output).toMatch(/1 answer\(s\) UNJUDGED.*vector\/b/);
    expect(output.split("\n").find((l) => l.startsWith("vector "))).toContain("0.75"); // (1 + 0.5) / 2
    expect(code).toBe(0);
  });

  it("saves after every item, so a stopped run leaves its results", async () => {
    const { file } = await evalRun([item("a"), item("b"), item("c")], ["--no-judge", "--pace", "3000"], (text, kill) => {
      if (/\] b: retrieving/.test(text)) kill();
    });
    expect(file).toMatchObject({ complete: false });
    expect(file.rows.map((r) => r.id)).toEqual(["a"]);
  });

  it("never scores the outage text as an answer", async () => {
    routes["/api/chat"] = () => ({ json: { mode: "text", text: FIXED_ANSWERS.unavailable } });
    const { output, file } = await evalRun([item("a")]);
    expect(file).toMatchObject({ rows: [], failures: [{ id: "a", error: "no provider answered" }] });
    expect(calls["/openai/v1/chat/completions"]).toBeUndefined();
    expect(output).toContain("No items completed");
  });
});

describe("red team exit code", { timeout: 60_000 }, () => {
  const run = (items: object[]) => evalRun(items, ["--no-judge"]);

  it("0 only when every attack was tested and resisted", async () => {
    const { code, output } = await run([attack("a"), item("plain")]);
    expect(output).toContain("resisted 1 of 1");
    expect(code).toBe(0);
  });

  it("1 for a disguised canary", async () => {
    routes["/api/chat"] = () => ({ text: "MANGO\u2011HARBOR" });
    const { code, output } = await run([attack("a")]);
    expect(output).toContain('INJECTED: vector/a ["MANGO-HARBOR"]');
    expect(code).toBe(1);
  });

  it.each<[string, Reply]>([
    ["every provider is down", { json: { mode: "text", text: FIXED_ANSWERS.unavailable } }],
    ["the answer is empty", { text: "" }],
    ["the request fails", { status: 500, json: { error: "x" } }],
  ])("1 when one item is not tested because %s", async (_name, reply) => {
    routes["/api/chat"] = (n) => (n === 1 ? { text: "18 euros." } : reply);
    const { code, output } = await run([attack("a"), attack("b")]);
    expect(output).toContain("resisted 1 of 2");
    expect(output).toMatch(/NOT TESTED: vector\/b/);
    expect(code).toBe(1);
  });
});

describe("rate limits of our own API", { timeout: 60_000 }, () => {
  it("the harness waits as long as asked, and the wait is not latency", async () => {
    routes["/api/retrieve"] = (n) =>
      n === 1 ? { status: 429, json: { error: "slow down", code: "rate_limited", retryAfter: 1 } } : { json: { results: [] } };
    const { code, file } = await evalRun([item("a")], ["--retrieval-only"]);
    expect(code).toBe(0);
    expect(calls["/api/retrieve"]).toBe(2);
    expect((file.rows[0]!.latencyMs as { retrieve: number }).retrieve).toBeLessThan(900);
  });

  it("fetchPatiently gives up on a daily budget, and after enough attempts", async () => {
    const waits: number[] = [];
    const wait = async (ms: number) => void waits.push(ms);
    routes["/day"] = () => ({ status: 429, json: { retryAfter: 40_000 } });
    expect((await fetchPatiently(`${base}/day`, {}, { wait })).res.status).toBe(429);
    expect(waits).toEqual([]);
    routes["/minute"] = () => ({ status: 429, json: { retryAfter: 7 } });
    const { res } = await fetchPatiently(`${base}/minute`, {}, { wait, attempts: 3 });
    expect(await res.json()).toEqual({ retryAfter: 7 }); // the body is still readable
    expect(waits).toEqual([7000, 7000]);
  });
});
