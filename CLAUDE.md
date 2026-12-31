# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

RAGBase — a RAG app (Next.js 15 App Router + Supabase): upload text/PDF, chunk and embed into pgvector, retrieve by vector or hybrid search (optional query rewrite and LLM rerank), and chat through a streaming LLM fallback chain or an optional LangGraph corrective-RAG agent. Retrieval quality is measured with an LLM-as-judge eval harness.

## Commands

```bash
npm run dev            # localhost:3000 against .env.local (dev:turbo, dev:clean also exist)
npm run build          # production build
npm run lint
npm run typecheck
npm test               # Vitest (tests/*.test.ts): no network, DB or LLM needed
npm run db:start       # local Supabase in Docker (db:stop keeps data, db:reset DELETES it)
npm run dev:local      # dev server against the local stack
npm run local -- <cmd> # any command against the local stack
npm run db:test        # RLS + ingestion SQL assertions on the local stack
npm run local -- docker compose --env-file .env.local up --build   # production image
npm run eval           # LLM-as-judge eval (evals/README.md; app must be running)
npm run local -- npm run eval:seed       # create eval user, load the fictional corpus
npm run local -- npm run eval:fixtures   # eval over that corpus
npm run local -- npm run eval:redteam    # prompt-injection set; seed a separate account first
npm run local -- npm run reembed         # re-embed all chunks (--dry counts; hosted needs --allow-remote)
```

A plain `npm run <script>` reads `.env.local`, which normally points at the **hosted** project.

CI (`.github/workflows/ci.yml`): lint → typecheck → test → build, plus a `database` job (migrations twice, then `supabase/tests/`). Evals are manual (they spend free-tier tokens).

Read `docs/ARCHITECTURE.md` (decisions, limitations) before changing auth, RLS, search or the API contract. Operating steps: `docs/RUNBOOK.md`.

## Environment variables

Copy `.env.example` to `.env.local`; it documents each one.

| Variable | Purpose |
|---|---|
| `NEXT_PUBLIC_SUPABASE_URL` / `NEXT_PUBLIC_SUPABASE_ANON_KEY` | **Required.** Browser-safe; data access runs as the signed-in user under RLS. Compiled in at build time |
| `SUPABASE_URL` | Optional server-side URL (falls back to the public one) |
| `GEMINI_API_KEY` | Embeddings (`gemini-embedding-001`) and LLM fallback |
| `GROQ_API_KEY` / `GROQ_MODEL` | Primary LLM; model defaults to `llama-3.3-70b-versatile` |
| `SUPABASE_SERVICE_ROLE_KEY` | `npm run reembed` only. No service-role client in `src/` |
| `UPSTASH_REDIS_REST_URL` / `_TOKEN` | Optional shared rate limits and caches; unset = in-memory limiter, no cache |
| `ALLOWED_ORIGINS` | Other origins this app is served from, exact scheme and port (no scheme = https) |
| `LANGFUSE_SECRET_KEY` / `_PUBLIC_KEY` / `_BASEURL` | Optional tracing |
| `LANGFUSE_RAW_CONTENT` | `true` turns off trace redaction |
| `SENTRY_DSN` / `LOG_LEVEL` | Optional error reporting (server only) and log threshold |
| `DAILY_CHAT_LIMIT` | Per-user daily LLM budget: chat, agent, and searches with rewrite/rerank (default 300) |
| `ALLOW_MOCK_EMBEDDINGS` | `true` allows mock vectors at ingest (offline demos; default off) |
| `EVAL_EMAIL` / `EVAL_PASSWORD` | Account the eval scripts sign in as |

Never put a server secret behind `NEXT_PUBLIC_*` or import server modules from `"use client"` files.

## Architecture

**UI:** `src/components/RAGBase.tsx` wires hooks (`src/hooks/`: state and API calls) to views (`src/components/views/`: markup). Browser-side API clients are in `src/lib/client/`. Business logic is in `src/lib/`.

**Ingest** (resumable): `POST /api/ingest` dedups by content hash, stores chunk text in `ingest_chunks` (202) → the client calls `POST /api/ingest/:id/process` until done; each call claims a leased batch, embeds (768 dims, L2-normalized) and upserts into `chunks`. `src/lib/ingestWorker.ts`: `indexed` only when all chunks are stored; 3 failed attempts per chunk, or staging that died (2 min), → `failed` with Retry. Retry rebuilds missing chunks from `documents.raw_text`, so `joinChunks`' blank-line separator and the chunker's "no blank line inside a chunk" belong together.

**Retrieve:** `POST /api/retrieve` → embed query → RPC `match_chunks` (HNSW, L2) or `hybrid_search_chunks` (HNSW ∪ full-text, RRF k=60; `ts_rank_cd` is returned as `bm25Score`). Optional `rewrite`, `rerank`, `filterDocumentId`; rewrite and rerank fail open. A search using either costs one unit of the daily LLM budget (a cache hit costs none); once spent, both are skipped, results still come back with `llmBudgetSpent: true`, uncached. Response also carries `degraded` / `embeddingSource`.

**Generate:** `POST /api/chat` `{ mode: "answer", question, chunkIds, history? }` or `{ mode: "summary", documentId }`. The server loads the text under RLS and writes the prompt. Chain: `groq stream → gemini stream → groq text → gemini text → fixed fallback text`. Streams `text/plain` with `X-Chat-Stream: 1`, else JSON `{ mode: "text" | "summary" }`. A mid-stream failure breaks the response; the UI keeps the text and marks it interrupted.

**Agent** (UI "Agent mode", default off): `POST /api/agent` `{ question, topK?, useHybrid?, filterDocumentId?, history?, answer? }` → `src/lib/agent/graph.ts` (`plan → retrieve → grade → ≤1 follow-up`), NDJSON events `step|context|delta|done|error`; `error` replaces `done`. Shares the chat daily budget. Never uses mock vectors. LangGraph is pinned exact and server-only (never import `graph.ts` client-side). Design: ARCHITECTURE §5d.

**Documents:** `GET /api/documents?limit&cursor&status=unfinished` (keyset pages, previews, totals on the first page), `GET /api/documents/:id` (full text), `.../:id/chunks`. `DELETE` one or all.

**Every API route** that calls an LLM must go through `guardLlmBudget`. Every route is exported through `withRoute` (request id, completion log). Data routes: `await guardRequest` (origin + IP limit) → `requireUser` → `setLogUser` → per-user limits → `parseBody(req, schema)` (`src/lib/api/schemas.ts`) → user-scoped Supabase client. GET document routes have no rate limit; DELETE has the IP limit only. Errors are `{ error, code }` via `apiError()`. `GET /api/health` (`?deep=1` checks the database) is unauthenticated.

**Auth:** Supabase cookie sessions (email/password or guest) or `Authorization: Bearer` for CLI. `src/middleware.ts` refreshes the session, redirects signed-out page loads to `/login` (never `/api/*`) and sets the nonce CSP. An unreachable auth server means "unknown", not signed out: app shell, API 503, cookies kept.

**Database:** `documents`, `chunks` (`vector(768)`, `user_id`, generated `fts`), `ingest_chunks` (staging). RLS on; RPCs are `SECURITY INVOKER`. Migrations `supabase/migrations/001`–`009`, in order; 005 has a manual backfill (RUNBOOK §2).

**LLM security** (`src/lib/llmSecurity/`): prompt isolation, streaming citation/address/metadata filter, trace redaction. Design and gaps: ARCHITECTURE §5h, §6.

**Caching** (Redis only): query embeddings 7 d, retrieve responses 5 min per user (`X-Cache`; `Cache-Control: no-cache` bypasses).

## Gotchas

- **Never run `npm run build` while a dev server runs** in the same checkout: pages lose their CSS.
- A production build on localhost needs `ALLOWED_ORIGINS=http://localhost:PORT` or browser POSTs get 403. Safari can't stay signed in there (`Secure` cookies).
- **Any route that writes documents/chunks must call `bumpUserCacheVersion`.** Never cache anything from mock vectors.
- `guardRequest` is async: an un-awaited call is a truthy Promise.
- **PostgREST cuts responses at 1,000 rows without an error**; page such queries (see `listChunks`).
- Every middleware return goes through `finish()`, or refreshed session cookies are lost. Server Supabase clients use `trackRefresh()`, the browser one `browserAuthFetch`, or a 429 deletes sessions.
- A new browser-side host goes in `src/lib/security/csp.ts`; a new inline script needs the nonce. Changing pdf.js (CDN) means updating `PDFJS_SCRIPTS` and `PDFJS_INTEGRITY` (`src/lib/client/pdf.ts`).
- Logs: never log content. Throw DB failures with `databaseError()`, mark provider errors with `markProviderError()`. Fields such as `query`, `content`, `name` are redacted. `logger.ts` also runs in middleware (edge) and in plain Node scripts, so use only edge-safe APIs there (`node:async_hooks` is) and never import `server-only`. Users never see provider text: failed documents store a message from `src/lib/ingestErrors.ts`.
- **Embedding fallback:** if Gemini fails at query time, search uses mock vectors (near-random). It is labelled (`degraded`, warning log, UI notice), not an error. Ingest fails instead of storing them.
- New LLM calls build prompts with `isolatedPrompt`: nothing interpolated in the instructions; pass the user's current question through `ask` and all other text through `quote`.
- New paths that show model text need `answerFilterFor` or `linkRemover`. Render it as text, never markdown.
- Trace redaction covers `input`/`output` only: no content in trace `metadata` or `statusMessage`.
- `FIXED_ANSWERS` (`llmSecurity/answer.ts`) is the app speaking, not a model. `metadata.ts` runs in the browser: no server imports, lookbehind or zod.
- Agent `deps` check the abort signal before each paid call: the graph keeps running after a disconnect.
- Reasoning models (`openai/gpt-oss-*`) spend hidden tokens first: caps below ~1024 can return empty text.
- Free tiers (checked July 2026): Groq's daily budget is per model (switch with `GROQ_MODEL`); Gemini text (`gemini-2.5-flash-lite`) allows 20 requests a day, `gemini-2.0-flash` none. Embeddings ~100/min.
- Re-running migration 007 restores the old claim function: run 009 again.
- After an embedding model change run `reembed`: query and chunk vectors must match.

## UI conventions

- Colors are CSS variables in `src/app/globals.css` (dark default, `:root[data-theme="light"]`); never hardcode. Tint with `color-mix()`. Status: `--accent` ready, `--warn` processing, `--danger` failed, `--info` sources (`.chip-*`). Shared inline styles: `src/components/styles.ts`.
- Fonts: `next/font/local`, files in `src/app/fonts/` (keep the `unicode-range` lines). Use `--font-sans|display|mono`, never literal family names. Restart dev after editing `tailwind.config.ts`.
- Tailwind preflight is off; `globals.css` has a minimal reset. Phone: `100dvh`, safe-area insets, 16px inputs, `min-width: 0`. Confirmations use `Dialog.tsx`, not `confirm()`.
- `next.config.js`: `recharts` stays in `transpilePackages` (React 19 crash); polling watch is on.

## What does not exist

- No browser or end-to-end tests (only a static-render test of chat messages); check UI changes by hand. `npm test` never touches a database.
- No deploy workflow, no down migrations, no queue or background worker (the browser drives ingestion).
- No CORS (same-origin only).
- The hosted Supabase project, Vercel, real Upstash and real Sentry are not verified against this code.
- `RAGBaseErrorBoundary.tsx` is not imported anywhere.
