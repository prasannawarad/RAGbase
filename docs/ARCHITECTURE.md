# RAGBase — Architecture & Decision Log

How the app is built, and **why** each choice was made. Every decision has the same shape:
the question, the realistic options, what was chosen and why, a one-line interview answer, and
an **Override** slot for you to disagree in writing. Decisions below were made by default
(Claude's recommendation) — read each one, and if you'd choose differently, write it in the
Override line and say so; the code is small enough to change.

Status legend: ✅ built and verified · 🧪 built, needs your Supabase steps · 📋 planned (not built).

## 1. Target architecture

```mermaid
flowchart LR
  B[Browser<br/>React client + Supabase JS] -->|cookie session| MW[Next.js middleware<br/>refresh session, redirect to /login]
  MW --> R[API route handlers]
  CLI[CLI tools e.g. npm run eval] -->|Bearer token| R
  R -->|1 guardRequest<br/>origin + rate limit| R
  R -->|2 requireUser| A[(Supabase Auth)]
  R -->|3 parseBody + zod| R
  R -->|user JWT, RLS applies| DB[(Postgres + pgvector<br/>HNSW + GIN indexes)]
  R -->|rate limits + caches| RD[(Upstash Redis<br/>optional)]
  B -->|poll /api/ingest/id/process| R
  R --> LLM[Groq / Gemini<br/>fallback chain]
  R -.->|optional| LF[Langfuse tracing]
```

Request path through a data route, in order — each layer rejects early and cheaply:

| # | Layer | Rejects with | Where |
|---|---|---|---|
| 1 | Same-origin check + per-IP rate limit | 403 / 429 | `src/lib/apiGuard.ts` |
| 2 | Authentication (cookie session or Bearer) | 401 | `src/lib/auth.ts` |
| 3 | Per-user rate limit + daily budget | 429 | `src/lib/apiGuard.ts` (`guardUser`, `guardDailyBudget`) |
| 4 | Body size cap, JSON parse, schema validation | 413 / 400 | `src/lib/api/http.ts`, `schemas.ts` |
| 5 | Row Level Security in the database | empty result / RLS error | `supabase/migrations/005_auth_tenancy.sql` |

Layer 5 is the one that matters most: even if layers 2–4 had a bug, a user's queries physically
cannot return another user's rows.

Contracts: every route's request schema lives in `src/lib/api/schemas.ts`; every error response is
`{ error: string, code: string, ...extra }` (`apiError()` in `src/lib/api/http.ts`).

## 2. Build stages

| Stage | Scope | Status |
|---|---|---|
| 0 | Contracts, size caps, error format, test runner, CI | ✅ |
| 1 | Auth (Supabase), tenancy, RLS | 🧪 code done; needs migration 005 + dashboard steps |
| 2 | HNSW index, indexed hybrid search, migrations | 🧪 code done; needs migration 006 |
| 3 | Redis rate limiting + caching | 🧪 code done; works without Redis, needs Upstash credentials to take effect |
| 4 | Resumable background ingestion | 🧪 code done; needs migration 007 |
| 5 | Connection security (headers, CSP, CORS, cookie flags) | 📋 |
| 6 | Observability (structured logs, Sentry, health) | 📋 |
| 7 | Frontend split, Docker, environments, runbook | 📋 |
| Later | LLM security & governance (prompt injection, PII, output checks) | 📋 |

## 3. Decisions — Stage 0: contracts & safety net

### D0.1 Request validation
- **Options:** hand-written `typeof` checks · zod · valibot/ajv
- **Chosen:** zod (`src/lib/api/schemas.ts`)
- **Why:** one schema is both the runtime check and the TypeScript type (`z.infer`), so the contract
  can't drift from the code. Hand-written checks were already inconsistent across routes (some coerced
  with `String(c)`, some silently defaulted bad `topK`). zod is the de-facto standard in Next.js.
- **Interview answer:** "I treat every request body as untrusted input and validate at the boundary
  with a schema that doubles as the type, instead of casting `req.json()`."
- **Override:** _______________________

### D0.2 Error contract
- **Options:** ad-hoc `{ error }` · RFC 7807 problem+json · `{ error, code }`
- **Chosen:** `{ error: string, code: string, ...extra }`
- **Why:** keeps `data.error` as a string so the existing client works unchanged, while `code` gives
  clients and tests a stable value to branch on. Full RFC 7807 would have meant rewriting every client
  error path for little gain at this size. Internal detail (Supabase messages) is only returned outside
  production (`devDetails`) — it used to leak table/column hints to any caller.
- **Interview answer:** "Stable machine-readable codes, human-readable messages, and no internals
  leaked in production."
- **Override:** _______________________

### D0.3 Size limits
- **Chosen:** body cap checked twice (declared `Content-Length`, then actual text length); per-field
  caps in the schemas (`LIMITS`). Ingest 6 MB / 3000 chunks / 4000 chars per chunk; everything else 256 KB.
- **Why:** `Content-Length` can be absent or wrong, so it's only the cheap first check. Limits sit well
  above what the UI produces (chunker targets ~500 chars) but stop a single request from burning
  embedding quota or memory.
- **Override:** _______________________

### D0.4 Test runner & CI
- **Options:** Jest · Vitest · node:test
- **Chosen:** Vitest + GitHub Actions (lint → typecheck → test → build)
- **Why:** Vitest runs TypeScript and the `@/` alias with almost no config and is fast. Tests target
  pure logic and the security-relevant seams (validators, rate limiter, auth gate, search mappers) —
  not the LLM, which is covered by `npm run eval`. Evals stay manual: they cost free-tier tokens, so
  they are not a CI gate yet.
- **Interview answer:** "Unit tests for deterministic code in CI; a separate LLM-judge eval for quality,
  because model output can't be asserted exactly and costs money to run."
- **Override:** _______________________

## 4. Decisions — Stage 1: auth & tenancy

### D1.1 Auth provider
- **Options:** Supabase Auth · NextAuth/Auth.js · Clerk
- **Chosen:** Supabase Auth
- **Why:** the data already lives in Supabase, and Supabase Auth issues the JWT that Postgres RLS reads
  via `auth.uid()` — so identity and data access share one source of truth. NextAuth would need its own
  user table plus custom JWT plumbing to reach RLS; Clerk adds a paid third party.
- **Interview answer:** "The database enforces tenancy from the same token the auth provider issues, so
  there's no gap between 'who is this' and 'what can they read'."
- **Override:** _______________________

### D1.2 Session transport
- **Options:** JWT in localStorage · httpOnly-style cookies via `@supabase/ssr` · server-side session store
- **Chosen:** cookie sessions (`@supabase/ssr`) + `Authorization: Bearer` for CLI clients
- **Why:** cookies work for server-rendered redirects (middleware) and aren't readable by page scripts
  the way localStorage is. Bearer support exists because `npm run eval` has no browser. Both paths end
  in the same user-scoped client.
- **Override:** _______________________

### D1.3 Where tenant isolation is enforced
- **Options:** (a) app code adds `.eq("user_id", …)` using the service-role key · (b) RLS with a
  user-scoped client
- **Chosen:** (b) RLS. The service-role client was **deleted** from `src/`; admin scripts build their own.
- **Why:** with (a), one forgotten `.eq()` is a cross-tenant data leak, and the service key bypasses all
  protection. With (b), the database refuses regardless of app bugs (verified: `supabase/tests/rls_isolation.sql`).
- **Interview answer:** "Defense in depth — the app authenticates, but the database independently refuses
  cross-tenant access, so an app-layer bug can't become a data breach."
- **Override:** _______________________

### D1.4 Denormalize `user_id` onto `chunks`
- **Options:** RLS on chunks via a join to `documents` · store `user_id` on each chunk
- **Chosen:** store it (indexed), and require in the policy that the parent document has the same owner
- **Why:** a join inside an RLS policy runs on every chunk row of every vector search. A plain column
  compare is cheap and index-friendly. The `WITH CHECK` still blocks planting chunks in someone else's
  document (test T2).
- **Override:** _______________________

### D1.5 Anonymous access
- **Options:** open to everyone · login required · login required + guest sign-in
- **Chosen:** login required, plus **"Continue as guest"** (Supabase anonymous sign-ins)
- **Why:** the public demo URL must stay usable for visitors without making the API anonymous. A guest is
  a real `auth.users` row, so RLS and rate limits work identically — no special-case code path.
- **Needs:** enable "Allow anonymous sign-ins" in the dashboard (see §7).
- **Override:** _______________________

## 5. Decisions — Stage 2: database layer

### D2.1 Vector index
- **Options:** none (exact scan) · ivfflat · HNSW
- **Chosen:** HNSW, `vector_l2_ops`, `m=16, ef_construction=64`
- **Why:** ivfflat picks its cluster centres from the rows present when it is built, so building it on an
  empty or tiny table gives poor recall; HNSW works on an empty table and holds recall as data grows, at the cost of more memory/build time — fine at this scale.
  Operator class matches `<->` (L2) used by the queries, otherwise the index would be silently ignored.
- **Verified:** `EXPLAIN` shows `Index Scan using chunks_embedding_hnsw_idx` at 20,000 rows.
- **Override:** _______________________

### D2.2 Hybrid search implementation
- **Options:** keep in-process BM25 over all rows · Postgres full-text + vector fused in SQL · external
  search engine (Elasticsearch/Typesense)
- **Chosen:** SQL function `hybrid_search_chunks`: HNSW top-100 ∪ GIN full-text top-100, fused with RRF (k=60)
- **Why:** the old path downloaded **every chunk's text and a full distance ordering** to the API server on
  every query — cost grew linearly with the corpus. Now only ~200 candidates are touched, using indexes,
  inside the database. An external engine would be one more service to run for a portfolio-scale app.
- **Behaviour change to know about:** the keyword leg is Postgres `ts_rank_cd`, not literal BM25. The
  response field is still called `bm25Score` so the UI contract is unchanged. Retrieval quality may move
  — **re-run `npm run eval -- --mode both` before and after applying migration 006** and compare.
- **Interview answer:** "Hybrid retrieval does two index lookups in the database and fuses them with
  reciprocal rank fusion; nothing scales with total corpus size except index depth."
- **Override:** _______________________

### D2.3 Migrations
- **Options:** paste SQL in the dashboard · Supabase CLI migrations · an ORM migrator
- **Chosen:** keep numbered SQL files in `supabase/migrations/`, written to be **idempotent**; apply with
  the SQL editor now, `supabase db push` later. 005/006 were tested end to end on a scratch Postgres.
- **Why:** 002–004 were repair patches to 001, which is what un-versioned dashboard edits produce. Numbered,
  re-runnable files are the minimum for repeatable environments; adopting the CLI is a Stage 7 task.
- **Override:** _______________________

## 5b. Decisions — Stage 3: rate limiting & caching

### D3.1 Redis provider and client
- **Options:** Upstash Redis (REST) · Vercel KV · self-hosted Redis · Postgres table
- **Chosen:** Upstash Redis via `@upstash/redis` (REST over HTTPS)
- **Why:** serverless functions can't hold a pooled TCP connection, and Upstash's REST API is stateless HTTP,
  so there's no connection management and a generous free tier. Vercel KV is Upstash underneath. A Postgres
  counter table would work but adds write load to the primary database on every request.
- **Override:** _______________________

### D3.2 Rate-limit algorithm and layers
- **Options:** fixed window · sliding window · token bucket; IP only vs IP + user
- **Chosen:** sliding window (`@upstash/ratelimit`, atomic Lua script), at **two layers** — per IP before
  auth, per user after auth — plus a **per-user daily budget** on `chat` (default 300, `DAILY_CHAT_LIMIT`)
  and `ingest` (100).
- **Why:** a fixed window lets a client burst 2× the limit at a window boundary; sliding doesn't. IP-only
  limits fail both ways (rotating IPs evades them; a shared office IP punishes innocent users), so the user
  layer is the real control. The daily budget protects the shared free-tier LLM quota, which is the actual
  scarce resource.
- **Interview answer:** "Limits are enforced at the edge by IP and again per authenticated user, with a daily
  cost budget — because request rate and spend are different problems."
- **Override:** _______________________

### D3.3 Failure behaviour (fail open vs closed)
- **Chosen:** Redis errors **or slowness (>1.5 s)** → the rate limiter falls back to the in-memory limiter;
  the cache treats it as a miss. Never "allow everything", never "fail the request".
- **Why:** `@upstash/ratelimit` by default *allows* the request after a 5 s timeout, which would silently
  turn limiting off whenever Redis is slow — so its timeout is disabled and ours falls back to the
  in-memory limiter (a weaker but still real limit). A cache outage should cost latency, not correctness.
- **Verified by tests:** erroring Redis, hung Redis, and no Redis at all.
- **Override:** _______________________

### D3.4 What is cached, and what deliberately is not
| Cached | Key | TTL | Why |
|---|---|---|---|
| Query embedding | `emb:v1:<model>:<dims>:<sha256(text)>` | 7 d | Gemini embedding is capped at 100/min on the free tier; same question repeats. Pure function of text, so shared across users. |
| Full retrieval response (incl. rewrite + rerank) | `ret:v1:<user>:<generation>:<sha256(request)>` | 5 min | A hit skips embedding, DB search **and** the LLM rerank/rewrite tokens. Per-user key — results are tenant data. |

Not cached: **chat answers** (LLM output; belongs with the later LLM-governance work), **document lists**
(they carry every document's full text — too large for Redis REST payloads; fix is pagination), and
**ingest-time chunk embeddings** (unique text, no reuse).
- **Guards:** a response built from the *mock embedding fallback* is never cached (it would stay near-random
  for the whole TTL after Gemini recovers). The embedding key includes the model + dimensions, so changing
  the model can't reuse stale vectors. `Cache-Control: no-cache` bypasses reads (the eval harness sends it,
  so evals measure the real pipeline). Responses carry `X-Cache: HIT | MISS | BYPASS`.
- **Known gap:** if rewrite/rerank fail open to a degraded result, that degraded result is cached for ≤5 min.
- **Override:** _______________________

### D3.5 Invalidation
- **Options:** TTL only · delete matching keys on write · version number in the key
- **Chosen:** per-user **generation counter** (`ver:<user>`) embedded in every retrieval key; ingest and both
  delete routes `INCR` it.
- **Why:** TTL-only would hide a just-uploaded document for up to 5 minutes. Deleting keys needs `SCAN`,
  which is slow and racy. A version bump invalidates all of a user's entries in one O(1) write; old keys just
  expire. Cost: one extra Redis read per retrieve.
- **Interview answer:** "Cache invalidation by key versioning: writes bump a counter, so stale entries become
  unreachable instead of having to be found and deleted."
- **Override:** _______________________

### D3.6 No in-memory cache fallback
- **Chosen:** without Redis the cache is a no-op.
- **Why:** each serverless instance would hold its own copy and the version bump can't reach the others, so
  an upload on one instance would leave stale results on another. Wrong answers are worse than slow ones.
  (Rate limiting *can* fall back to memory because the worst case is a looser limit, not wrong data.)
- **Override:** _______________________

## 5c. Decisions — Stage 4: background ingestion

```mermaid
sequenceDiagram
  participant UI as Browser
  participant API as /api/ingest
  participant W as /api/ingest/:id/process
  participant DB as Postgres
  participant G as Gemini
  UI->>API: chunks (text only)
  API->>DB: document status=queued + ingest_chunks (staging)
  API-->>UI: 202 {document}
  loop until indexed or failed
    UI->>W: process
    W->>DB: claim_ingest_batch (lease, SKIP LOCKED)
    W->>G: embed 8 chunks
    W->>DB: upsert chunks, delete staged, progress
    W-->>UI: {status, chunksDone, chunkCount}
  end
```

### D4.1 Where the work runs
- **Options:** (a) keep embedding inside the upload request · (b) browser drives an idempotent `process` endpoint ·
  (c) message queue (Upstash QStash) calling a worker route · (d) Postgres `pg_cron` + Edge Function
- **Chosen:** (b), written so (c) can replace the driver without touching the worker.
- **Why:** (a) is the bug being fixed — a 3,000-chunk document needs 3,000 Gemini calls at ≤100/min, far beyond a
  serverless request. (c) is the "real" background answer but needs a public callback URL (not localhost), signing-key
  verification and one more service; (d) is Supabase-specific and harder to run locally. (b) works everywhere today,
  stays resumable, and `processDocument()` takes no browser input.
- **Honest trade-off:** if the user closes the tab, embedding *pauses* (it resumes automatically the next time the app
  loads, because staged text lives in the database). It is resumable, not unattended.
- **Interview answer:** "Ingestion is a state machine in the database, advanced by an idempotent worker endpoint.
  Who calls it — the browser now, a queue later — is a deployment detail."
- **Override:** _______________________

### D4.2 Staging table instead of a nullable embedding column
- **Chosen:** `ingest_chunks(document_id, chunk_index, content, attempts, claimed_at)`; real rows only ever land in `chunks`.
- **Why:** `chunks` stays an invariant — *every row is searchable and has a real vector* — so search functions and the HNSW
  index need no `WHERE embedding IS NOT NULL`. Pending work and finished data have different lifecycles and are stored apart.
- **Override:** _______________________

### D4.3 Concurrency: leases, not locks held across the network call
- **Chosen:** `claim_ingest_batch()` — one `UPDATE … WHERE id IN (SELECT … FOR UPDATE SKIP LOCKED) RETURNING *` that stamps
  `claimed_at` and bumps `attempts`. A lease (120 s) expires if the worker dies. Chunk writes are upserts on
  `(document_id, chunk_index)`.
- **Why:** two tabs (or a retry plus a resume) can call `process` at once. `SKIP LOCKED` gives each caller *different* rows
  without blocking; holding a row lock for the length of a Gemini call would stall everyone; the upsert makes a crash between
  "write chunks" and "delete staging" harmless.
- **Verified:** on a real Postgres with two concurrent sessions — A claimed rows 0–4 and, while A still held its transaction,
  B claimed 5–9 in 50 ms; expired leases are re-claimable; chunk rewrite yields one row (`supabase/tests/ingest_claim.sql`).
- **Override:** _______________________

### D4.4 Status model and failure policy
- **Chosen:** `queued → processing → indexed | failed`, plus `chunks_done`, `error`. An embedding error releases the claim and
  the caller retries; after **3 attempts per chunk** the document becomes `failed` with the message, staged text is kept, and
  the UI offers **Retry** (resets attempts).
- **Why:** quota errors are usually transient (retry), but an infinite retry loop burns the day's quota — so failure is bounded
  and visible. Partially indexed documents are searchable while processing; the document list shows `embedding 12/40…`.
- **Override:** _______________________

### D4.5 ⚠ Behaviour change — no silent mock embeddings at ingest
- **What changed:** the old ingest path swallowed any Gemini error and stored deterministic **mock vectors**. The worker now
  retries and then fails the document instead. The mock fallback is still used for *query* embeddings, and ingest can opt back in
  with `ALLOW_MOCK_EMBEDDINGS=true` (offline demos).
- **Why this deviates from "keep fallback chains intact":** a mock vector written to the database is permanent — retrieval for
  that document is near-random until a full `npm run reembed`, and nothing signals it. A visible `failed` state plus Retry is
  recoverable; silent corruption is not. This is the one place the fallback does more harm than good.
- **Override:** _______________________ *(if you disagree, set `ALLOW_MOCK_EMBEDDINGS=true` — no code change needed)*

### D4.6 Idempotent uploads
- **Chosen:** SHA-256 of the chunk text, unique per user (`documents_user_hash_uidx`). A repeat upload returns the existing
  document (`duplicate: true`) and spends no embedding quota; a race between two identical uploads is settled by the unique index.
- **Override:** _______________________

## 5d. Decisions — Stage 5: agentic RAG (`/api/agent`)

```mermaid
flowchart LR
  Q[question] --> P[plan: ≤2 sub-queries]
  P --> R[retrieve: all queries in parallel, merge + dedup]
  R --> G[grade: relevant ids, sufficient?, follow-up]
  G -- "insufficient, round < 2, new query" --> R
  G -- otherwise --> A[answer: streamed, topK graded chunks]
```

### D5.1 New route, not a rewrite of `/api/chat`
- **Chosen:** `POST /api/agent` (body: the *question*; server owns retrieval and every prompt). `/api/chat` and the one-shot
  UI path are unchanged; the UI's **Agent mode** toggle is off by default.
- **Why:** `/api/chat` receives a prompt the browser already built — an agent that decides *what to retrieve next* has to run
  retrieval server-side. A separate route keeps the proven path intact and makes A/B evals a config flag (`--configs hybrid,hybrid+agent`).
  Same rule as rerank/rewrite in Phase 2: default on only after evals show a gain.
- **Override:** _______________________

### D5.2 Corrective RAG with hard bounds, not a free ReAct loop
- **Chosen:** fixed graph `plan → retrieve → grade → (one follow-up retrieve) → answer` in LangGraph JS (`src/lib/agent/graph.ts`).
  Caps: 3 queries/round, 2 rounds, 12 graded previews (400 chars). Worst case 4 LLM calls + answer; typical 2 + answer. A
  follow-up that repeats a searched query, or a round that adds no new chunks, ends the loop without another LLM call.
- **Why:** free-tier token budgets make unbounded tool loops a quota risk, and a fixed graph is evaluable — each step's effect
  shows up in the eval trace. The grader also *filters* context (fixes Phase 2's low context-relevance, caused by topK noise).
- **Fail-open everywhere:** planner/grader errors or malformed JSON degrade to one-shot RAG (search the question, use top chunks).
  Unlike `/api/retrieve`, query embedding does **not** fall back to mock vectors here — a failed embed counts as a failed search.
- **Fair A/B:** the answer gets at most `topK` chunks, the same budget as one-shot RAG, so a gain means better *selection*.
- **Override:** _______________________

### D5.3 Generation outside the graph; NDJSON stream
- **Chosen:** the graph ends at "context chosen"; the route then streams the answer with the same provider chain as `/api/chat`.
  Wire format is NDJSON events (`step`, `context`, `delta`, `done`, `error` — `src/lib/agent/events.ts`), parsed by the UI and the eval harness.
- **Why:** reuses the streaming fallback chain instead of re-implementing it inside a node, and lets the UI show each step live.
  Errors before streaming starts keep the `{ error, code }` JSON contract; after headers are sent they arrive as an `error` event.
- **Gotcha:** with a reasoning model (`GROQ_MODEL=openai/gpt-oss-*`), a 300-token cap returned *empty* plan/grade output — hidden
  reasoning ate the budget. Plan/grade calls use 1024 max tokens and treat empty output as a failure.
- **Override:** _______________________

## 6. Known limitations (be honest about these)

- **HNSW + tenant filter can under-return.** pgvector applies the `user_id` filter *after* the index
  returns its nearest candidates. With many tenants, a mid-sized tenant's query may get fewer than `k`
  rows. Fix when it matters: pgvector ≥ 0.8 `SET hnsw.iterative_scan = relaxed_order` (not hard-coded
  here because it errors on older pgvector), or partition by tenant. Tiny tenants are safe — the planner
  switches to a btree plan (tested with a 1-chunk user next to a 20,000-chunk user).
- **Without Upstash credentials the rate limiter is in-memory** (per serverless instance, resets on cold start) and nothing is cached. Set `UPSTASH_REDIS_REST_URL` / `UPSTASH_REDIS_REST_TOKEN` to get the shared limits and caches. The Redis path is covered by mocked tests only — it has not been run against a real Upstash database yet.
- **Query-time embedding fallback is still silent** — a Gemini outage degrades *search* to near-random while
  returning 200 (ingest no longer does this, see D4.5). Made loud in Stage 6.
- **Ingestion pauses if the browser is closed** (D4.1) and resumes on the next visit; a queue would remove this.
- **Gemini's free tier (~100 embed calls/min) is the throughput ceiling:** a 3,000-chunk document takes ~30 min.
  Batches of 8 with automatic back-off stay inside the limit, but they don't raise it.
- **`GET /api/documents` returns every document's full text.** Pagination belongs with the Stage 7 UI split.
- **The agent route has only been run against an in-memory corpus** (real Groq calls, BM25 stand-in for Postgres) — the
  Supabase project was paused during Stage 5, so `/api/agent` → `match_chunks` is verified only to the auth/guard layer.
- **Agent mode ignores conversation-independent tuning** (rerank, rewrite, similarity threshold); the grader replaces the threshold.
- **Not yet verified against your live Supabase project** — see §7. Everything in §1–5 was verified
  by unit tests (54), a production build, and a scratch-Postgres run of the migrations.

## 7. Applying Stages 1–2 to your Supabase project (your steps)

Do these in order. Applying the code before the SQL will break ingest and search.

1. **Back up / decide on existing data.** Existing rows have no owner and become invisible after 005.
   Either keep them (backfill, step 4) or discard them (`delete from public.documents where user_id is null;`).
2. **Dashboard → Authentication:** keep Email enabled; turn on **Allow anonymous sign-ins**; set the
   Site URL to your deployed domain (and add `http://localhost:3000/auth/callback` and
   `<your-domain>/auth/callback` to Redirect URLs). For fast local testing you can disable "Confirm email".
3. **SQL editor:** run `005_auth_tenancy.sql`.
4. **Sign up once** in the app, copy your user id (Authentication → Users), run the two `update … set user_id`
   statements from the BACKFILL section of 005, then **run 005 again** so `NOT NULL` is applied.
5. **SQL editor:** run `006_search_indexes.sql`.
6. **`.env.local`:** `NEXT_PUBLIC_SUPABASE_ANON_KEY` is now **required** (it was optional before). For
   `npm run eval`, also set `EVAL_EMAIL` / `EVAL_PASSWORD` for an account that owns the documents the
   golden dataset asks about.
7. Re-run `npm run eval -- --mode both` and compare with the pre-change results in `evals/results/`.
8. **Stage 4:** run `007_background_ingestion.sql` (after 005/006). Existing documents are marked complete automatically.
   Then upload a document: it should appear immediately as `embedding n/N…` and finish as indexed; reload mid-upload and it
   resumes.
9. **Optional (Stage 3):** create a free Upstash Redis database, copy its REST URL and token into
   `UPSTASH_REDIS_REST_URL` / `UPSTASH_REDIS_REST_TOKEN` (local `.env.local` and Vercel). No SQL needed.
   Verify with two identical retrieve calls: the second should return `X-Cache: HIT`.

To re-verify the SQL yourself on a scratch database: `supabase/tests/local_stubs.sql` then
`supabase/tests/rls_isolation.sql` (needs local Postgres + pgvector).
