/**
 * Loads the fictional eval corpus (evals/fixtures/) into the eval user's account, through the same
 * public API the UI uses, so `npm run eval:fixtures` has something to query.
 *
 *   npm run local -- npm run eval:seed                 # local Supabase, app on :3000
 *   npm run local -- npm run eval:seed -- --base http://localhost:3103
 *   ... -- --reset          delete and re-ingest these documents (e.g. after switching from mock
 *                           to real embeddings: unchanged text is otherwise deduplicated)
 *   ... -- --allow-remote   permit a non-local app or Supabase project
 *
 * Needs EVAL_EMAIL, EVAL_PASSWORD, the Supabase URL and anon key. The account is created if missing.
 * The app being seeded needs GEMINI_API_KEY (or ALLOW_MOCK_EMBEDDINGS=true for offline plumbing tests).
 */
import fs from "node:fs";
import path from "node:path";
import { chunkText } from "../src/lib/chunker";
import { loadEnvLocal } from "./lib/env";
import { remoteTargets } from "./lib/localGuard";

loadEnvLocal();

function arg(name: string, fallback: string): string {
  const i = process.argv.indexOf(`--${name}`);
  const value = i !== -1 ? process.argv[i + 1] : undefined;
  return value ?? fallback;
}
const flag = (name: string) => process.argv.includes(`--${name}`);

const BASE = arg("base", "http://localhost:3000").replace(/\/+$/, "");
const FIXTURES = path.join(process.cwd(), "evals", "fixtures");
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

type Doc = { id: string; name: string; status: string };
type Progress = { status: string; chunksDone: number; chunkCount: number; error?: string };

let authHeaders: Record<string, string> = {};

/** Signs in, creating the account first if it does not exist yet. */
async function signIn(url: string, anon: string, email: string, password: string): Promise<void> {
  const auth = async (endpoint: string) => {
    const res = await fetch(`${url}/auth/v1/${endpoint}`, {
      method: "POST",
      headers: { apikey: anon, "Content-Type": "application/json" },
      body: JSON.stringify({ email, password }),
    });
    const body = (await res.json()) as { access_token?: string; error_description?: string; msg?: string };
    return { token: body.access_token, error: body.error_description || body.msg || `HTTP ${res.status}` };
  };
  let result = await auth("token?grant_type=password");
  if (!result.token) {
    result = await auth("signup");
    if (!result.token) {
      throw new Error(
        `Could not sign in or sign up ${email}: ${result.error}. ` +
          `Check EVAL_PASSWORD, or (hosted projects with "Confirm email" on) confirm the account first.`
      );
    }
    console.log(`Created eval account ${email}`);
  }
  authHeaders = { Authorization: `Bearer ${result.token}` };
}

/** fetch against the app, waiting out 429s, throwing on any other error status. */
async function api<T>(route: string, init: RequestInit = {}): Promise<T> {
  for (let attempt = 0; ; attempt++) {
    const res = await fetch(`${BASE}${route}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...authHeaders },
    });
    if (res.status === 429 && attempt < 10) {
      const seconds = Number(res.headers.get("retry-after")) || 5;
      if (seconds <= 120) {
        await sleep(seconds * 1000);
        continue;
      }
    }
    if (!res.ok) throw new Error(`${init.method ?? "GET"} ${route} -> ${res.status}: ${await res.text()}`);
    return (await res.json()) as T;
  }
}

/** Calls the resumable process endpoint until the document is indexed. */
async function index(doc: Doc): Promise<void> {
  let query = doc.status === "failed" ? "?retry=1" : "";
  let lastDone = -1;
  let stalls = 0;
  while (stalls <= 10) {
    const p = await api<Progress>(`/api/ingest/${doc.id}/process${query}`, { method: "POST" });
    query = "";
    if (p.status === "indexed") {
      console.log(`  indexed ${doc.name} (${p.chunksDone}/${p.chunkCount} chunks)`);
      return;
    }
    if (p.status === "failed") throw new Error(`${doc.name} failed to index: ${p.error}`);
    stalls = p.chunksDone > lastDone ? 0 : stalls + 1;
    lastDone = p.chunksDone;
    if (stalls) await sleep(Math.min(2000 * stalls, 15_000));
  }
  throw new Error(`${doc.name}: indexing is not making progress (is GEMINI_API_KEY set for the app?)`);
}

async function main() {
  const url = (process.env.SUPABASE_URL || process.env.NEXT_PUBLIC_SUPABASE_URL || "").trim().replace(/\/+$/, "");
  const anon = (process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY || "").trim();
  const email = process.env.EVAL_EMAIL?.trim() ?? "";
  const password = process.env.EVAL_PASSWORD ?? "";
  const missing = [
    !url && "SUPABASE_URL (or NEXT_PUBLIC_SUPABASE_URL)",
    !anon && "NEXT_PUBLIC_SUPABASE_ANON_KEY",
    !email && "EVAL_EMAIL",
    !password && "EVAL_PASSWORD",
  ].filter(Boolean);
  if (missing.length) throw new Error(`Missing: ${missing.join(", ")}. See evals/README.md.`);

  const remote = remoteTargets({ app: BASE, supabase: url });
  if (remote.length && !flag("allow-remote")) {
    throw new Error(
      `Refusing to create accounts or write data on a non-local target: ${remote.join(", ")}. ` +
        `For local Supabase run \`npm run local -- npm run eval:seed\`, or pass --allow-remote on purpose.`
    );
  }

  await signIn(url, anon, email, password);

  const files = fs.readdirSync(FIXTURES).filter((f) => /\.(md|txt)$/.test(f)).sort();
  if (flag("reset")) {
    const { documents } = await api<{ documents: Doc[] }>("/api/documents");
    for (const d of documents.filter((d) => files.includes(d.name))) {
      await api(`/api/documents/${d.id}`, { method: "DELETE" });
      console.log(`  deleted ${d.name}`);
    }
  }

  for (const name of files) {
    const chunks = chunkText(fs.readFileSync(path.join(FIXTURES, name), "utf8")).map((c) => c.text);
    const { document, duplicate } = await api<{ document: Doc; duplicate: boolean }>("/api/ingest", {
      method: "POST",
      body: JSON.stringify({ documentName: name, chunks, fileType: "text" }),
    });
    if (duplicate && document.status === "indexed") console.log(`  already indexed: ${name}`);
    else await index(document);
  }
  console.log(`Seeded ${files.length} documents for ${email}. Next: npm run eval:fixtures`);
}

main().catch((e) => {
  console.error(e instanceof Error ? e.message : e);
  process.exit(1);
});
