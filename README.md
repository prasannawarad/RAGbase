# 🚀 RAGBase

> A Retrieval-Augmented Generation (RAG) app with hybrid search (keyword + vector), streaming AI responses, and per-user data isolation on Supabase.

---

## 🔗 Demo

The hosted demo is offline for now, because its database can't be reached. You can still run RAGBase locally with your own keys (see **Setup** below), or read [how it works](https://prasannawarad.com/work/ragbase/).

---

## 🧠 Overview

RAGBase is a full-stack document intelligence system that lets you:

* Upload documents (PDF, TXT, MD, CSV) or paste text
* Convert them into vector embeddings
* Store them in Postgres with pgvector
* Retrieve relevant context using hybrid search
* Generate streaming AI responses with source attribution

---

## 🎯 Why this project

Most RAG examples rely only on vector search and client-side logic. RAGBase adds the parts around that:

* Server-side embeddings and retrieval, with both search modes running on database indexes
* Per-user isolation enforced by Row Level Security
* Resumable ingestion and a streaming LLM fallback chain
* A retrieval eval harness, structured logs and a runbook

---

## ✨ Features

* 📄 Multi-format upload with resumable embedding and Retry on failure
* ✂️ Sentence-aware chunking with overlap
* 🔍 Vector search (HNSW) or hybrid search (vector + Postgres full-text, fused with RRF)
* 🔁 Optional query rewrite and LLM rerank
* 🤖 Optional agent mode (LangGraph corrective RAG), off by default
* ⚡ Streaming answers from Groq, with Gemini fallback
* 📚 Source attribution with `[Source N]` citations and a sources drawer (Esc closes, focus is trapped)
* 🗂 Paginated document list and a chunk inspector (browse + search)
* 📊 Analytics dashboard (chunks per document, confidence distribution)
* 🛡 Prompt-injection defences: isolated prompts, a server-side filter for citations and links, redacted traces and a red-team set
* 🔐 Email or guest sign-in, nonce Content-Security-Policy, rate limits and daily budgets
* 🔭 Structured logs, `/api/health`, optional Langfuse tracing and Sentry error reporting
* ⚠️ A visible notice when search falls back to mock embeddings or an answer is cut off

---

## 🧱 Tech Stack

| Layer | Technology |
| ----- | ---------- |
| Frontend | Next.js 15 (App Router), React 19, TypeScript |
| Backend | Next.js API routes (Node runtime) |
| Database / Auth | Supabase (PostgreSQL + pgvector, Supabase Auth) |
| Embeddings | Google Gemini (`gemini-embedding-001`, 768-dim) |
| LLM (primary) | Groq (`llama-3.3-70b-versatile`, override with `GROQ_MODEL`) |
| LLM (fallback) | Google Gemini (`gemini-2.5-flash-lite`) |
| Agent | LangGraph JS |
| Cache / limits | Upstash Redis (optional) |
| Styling | Tailwind CSS |
| Charts | Recharts |
| Typography | `next/font/local` (Instrument Sans, Fraunces, JetBrains Mono) |
| Tests / CI | Vitest, SQL assertion suites, GitHub Actions |

---

## 🧠 Architecture

### Ingest Pipeline

```text
Client: chunk → /api/ingest (store text) → /api/ingest/:id/process (embed in batches, repeat) → chunks
```

* Documents are chunked in the browser (sentence-aware, configurable size and overlap)
* The server stores the chunk text, then embeds it in small batches; a reload resumes where it stopped
* Uploading the same text twice does not spend embedding quota again

### Retrieval Pipeline

```text
Client → /api/retrieve → embed query (Gemini) → vector (+ full-text, RRF) in Postgres → results
```

### Chat Pipeline

```text
/api/chat: Groq stream → Gemini stream → Groq text → Gemini text → fallback
```

---

## 🧩 Key Design Decisions

* **Groq primary, Gemini fallback** — fast inference with a second provider when it fails
* **Search inside Postgres** — HNSW and full-text indexes, so the API server never loads the whole corpus
* **The server writes every prompt** — the browser sends a question and chunk ids, and answers are filtered before they leave
* **Row Level Security** — the database refuses cross-user access even if the app has a bug
* **Ingestion as a state machine** — resumable without a queue service

Each decision, its alternatives and the known limitations are in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## 📁 Project Structure

```text
src/
├── app/
│   ├── api/            ← chat, agent, retrieve, ingest, documents, health
│   ├── login/          ← email/password + guest sign-in
│   ├── auth/           ← email-confirm callback, sign-out
│   ├── fonts/
│   ├── layout.tsx
│   └── page.tsx
├── components/         ← RAGBase.tsx (shell), views/, shared UI
├── hooks/              ← state and API calls for the views
├── lib/
│   ├── agent/          ← LangGraph graph, prompts, stream events
│   ├── api/            ← request schemas, error contract, document queries
│   ├── client/         ← browser-side API clients, PDF extraction
│   ├── llmSecurity/    ← prompt isolation, answer filter, trace redaction
│   ├── security/       ← CSP, cookie flags, auth timeouts
│   ├── supabase/
│   └── …               ← search, chunker, ingest worker, providers, rate limit, cache, logger
├── instrumentation.ts
└── middleware.ts       ← session refresh, login redirect, CSP
scripts/                ← eval, eval seed, re-embed, local Supabase wrapper, SQL tests
supabase/               ← config.toml, migrations/ (001–009), tests/
tests/                  ← Vitest unit tests
evals/                  ← eval harness docs and a fictional corpus
docs/                   ← ARCHITECTURE.md, RUNBOOK.md
Dockerfile, docker-compose.yml
```

---

## ⚙️ Setup

You need Node.js 22 (the version CI and Docker use), a Gemini key and a Groq key:
[Gemini](https://aistudio.google.com/app/apikey), [Groq](https://console.groq.com/keys).

```bash
git clone https://github.com/prasannawarad/RAGbase.git
cd RAGbase
npm install
```

### Option A: local Supabase (needs Docker)

Put the two LLM keys in `.env.local`:

```env
GEMINI_API_KEY=your_gemini_key
GROQ_API_KEY=your_groq_key
```

```bash
npm run db:start     # starts Postgres, PostgREST and Auth, and applies all migrations
npm run dev:local    # http://localhost:3000, pointed at the local stack
```

`npm run local -- <command>` runs any command against that stack, `npm run db:test` checks Row Level Security,
and `npm run db:stop` stops it. A production container: see [`docs/RUNBOOK.md`](docs/RUNBOOK.md).

### Option B: hosted Supabase

Create `.env.local` (see `.env.example` for every variable):

```env
GEMINI_API_KEY=your_gemini_key
GROQ_API_KEY=your_groq_key
NEXT_PUBLIC_SUPABASE_URL=https://your-project.supabase.co
NEXT_PUBLIC_SUPABASE_ANON_KEY=your_anon_key
```

In the Supabase **SQL Editor**, run every file in `supabase/migrations/` **in order**, `001` to `009`. Enable
**Authentication → Allow anonymous sign-ins** for the "Continue as guest" button. Existing data from before
authentication needs a one-time backfill: see [`docs/RUNBOOK.md`](docs/RUNBOOK.md) §2. Then:

```bash
npm run dev
```

Optional: `UPSTASH_REDIS_REST_URL` / `UPSTASH_REDIS_REST_TOKEN` (shared rate limits and caching), Langfuse keys
(tracing), `SENTRY_DSN` (error reporting). `SUPABASE_SERVICE_ROLE_KEY` is only needed for `npm run reembed`.

---

## ✅ Tests and Evals

```bash
npm run lint
npm run typecheck
npm test
```

CI runs these and a build, and applies the migrations to a scratch Postgres to run the SQL assertions.
Retrieval quality, answer quality and resistance to prompt injection are measured separately with a live model: see
[`evals/README.md`](evals/README.md). The defences reduce the risk of prompt injection; they do not remove it
(limits in [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) §6).

---

## 🚀 Deployment (Vercel)

1. Upgrading a project that ran a version without login? Do [RUNBOOK §2](docs/RUNBOOK.md) "Before anything else" first.
   Then apply any new migrations to the Supabase project
2. Push to GitHub and import the repo at [vercel.com](https://vercel.com)
3. Add the environment variables in project settings
4. Deploy

```bash
npm run build
npm start
```

A production build served outside Vercel (including on localhost) needs `ALLOWED_ORIGINS` set to the exact
origin in the browser, for example `http://localhost:3000`.

---

## 🧪 Dev Notes

* Don't run `npm run build` while the dev server is running; both write `.next` and pages lose their CSS
* If the dev server misbehaves or reports a missing chunk module, run `npm run dev:clean`
* If the hosted app shows chunk-missing errors after a large change, use "Clear cache and redeploy" in Vercel
* Never put `SUPABASE_SERVICE_ROLE_KEY` in `NEXT_PUBLIC_*` variables

---

## 🔮 Future Improvements

* Stronger PII handling: detect names and addresses, not only patterns
* A queue to drive ingestion when the browser is closed
* Browser end-to-end tests

---

## 📄 Resume Summary

Built a RAG system with hybrid retrieval (pgvector HNSW + Postgres full-text + RRF), resumable server-side Gemini embedding, streaming LLM responses with provider fallback (Groq, Gemini), and Row Level Security tenancy, using Next.js and Supabase.

---

## 👤 Author

**Prasanna Warad**

---

<p align="center">
  <sub>Next.js · Supabase · Groq · Gemini · Hybrid Search</sub>
</p>
