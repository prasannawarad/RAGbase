# RAGBase — Architecture & Decision Log

How the app is built, and **why** each choice was made. Every decision has the same shape:
the question, the realistic options, what was chosen and why, a one-line interview answer, and
an **Override** slot for you to disagree in writing. Decisions below were made by default
(Claude's recommendation) — read each one, and if you'd choose differently, write it in the
Override line and say so; the code is small enough to change.

Status legend: ✅ built and verified (unit tests, plus a local Supabase stack or a browser where it matters) ·
🧪 built, but not yet run against the real service · 📋 planned (not built).
"Verified" never means the hosted Supabase project or the Vercel deployment: neither has been checked with this code.

## 1. Target architecture

```mermaid
flowchart LR
  B[Browser<br/>React client + Supabase JS] -->|cookie session| MW[Next.js middleware<br/>session, redirect to /login, CSP nonce]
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
  R -.->|optional| SE[Sentry error events]
```

Request path through a data route, in order — each layer rejects early and cheaply:

| # | Layer | Rejects with | Where |
|---|---|---|---|
| 1 | Same-origin check + per-IP rate limit | 403 / 429 | `src/lib/apiGuard.ts` |
| 2 | Authentication (cookie session or Bearer) | 401 | `src/lib/auth.ts` |
| 3 | Per-user rate limit + daily budget | 429 | `src/lib/apiGuard.ts` (`guardUser`, `guardDailyBudget`) |
| 4 | Body size cap, JSON parse, schema validation | 413 / 400 | `src/lib/api/http.ts`, `schemas.ts` |
| 5 | Row Level Security in the database | empty result / RLS error | `supabase/migrations/005_auth_tenancy.sql` |

The two `GET /api/documents` routes and the chunks route skip layers 1 and 3 (authenticated, not rate-limited);
the two delete routes skip layer 3. Every API route is also wrapped in `withRoute` (request id and one completion
line, D6.2).

Layer 5 is the one that matters most: even if layers 2–4 had a bug, a user's queries physically
cannot return another user's rows.

Contracts: every route's request schema lives in `src/lib/api/schemas.ts`; every error response is
`{ error: string, code: string, ...extra }` (`apiError()` in `src/lib/api/http.ts`).

## 2. Build stages

| Stage | Scope | Status | Decisions |
|---|---|---|---|
| 0 | Contracts, size caps, error format, test runner, CI | ✅ | §3 |
| 1 | Auth (Supabase), tenancy, RLS | ✅ local · hosted needs migration 005 + dashboard steps | §4 |
| 2 | HNSW index, indexed hybrid search, migrations | ✅ local · hosted needs migration 006 | §5 |
| 3 | Redis rate limiting + caching | 🧪 tested with mocks only, never against a real Upstash database | §5b |
| 4 | Resumable background ingestion | ✅ local · hosted needs migrations 007 and 009 | §5c |
| 4b | Agentic RAG (`/api/agent`), off by default | ✅ | §5d |
| 5 | Connection security: CSP, headers, origin check, cookies, auth outages | ✅ local | §5e |
| 6 | Observability: structured logs, error reporting, health | ✅ (Sentry against a stub only) | §5f |
| 7 | Frontend split, pagination, Docker, local Supabase, SQL in CI, runbook | ✅ local (the new CI database job has not run on GitHub yet) | §5g |
| 8 | LLM security: prompt isolation, ids-only chat, answer filter, trace redaction, red team | ✅ unit tests, local stack, live red team on 9 documents · known gaps in §6 | §5h |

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
- **Chosen:** Vitest + GitHub Actions (lint → typecheck → test → build; a second job tests the SQL, D7.5)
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
- **Why:** cookies reach the server, so the middleware can redirect and API routes can act as the user.
  They are **not** `httpOnly`: page scripts can read them, much like localStorage (D5.4). Bearer support
  exists because `npm run eval` has no browser. Both paths end in the same user-scoped client.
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
- **Measured** (local stack, real embeddings, the 20-question fixture corpus, 17 of them scored): vector
  coverage 0.94 / MRR 0.82, hybrid 1.00 / 0.85 at top 5. Too small a corpus to generalise from.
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
  re-runnable files are the minimum for repeatable environments. The Supabase CLI now applies them to the
  local stack (D7.4); the hosted project still uses the SQL editor.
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
  auth, per user after auth — plus **per-user daily budgets**: answers and LLM search steps
  (`DAILY_CHAT_LIMIT` each, default 300) and `ingest` (100).
- **What the LLM budgets count:** answers: each chat, summary and agent request, 429 once spent. Search steps: each search
  that asks for rewrite and/or rerank (one unit, and none on a cache hit). Search still works without an LLM, so once they
  are spent it skips both steps, returns `llmBudgetSpent: true` and does not cache the result. The two are counted apart
  because a shared budget let a search use up the answer it was for.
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
  in-memory limiter (a per-instance fixed window: weaker but still a limit). A cache outage should cost
  latency, not correctness.
- **Verified by tests:** erroring Redis, hung Redis, and no Redis at all.
- **Override:** _______________________

### D3.4 What is cached, and what deliberately is not
| Cached | Key | TTL | Why |
|---|---|---|---|
| Query embedding | `emb:v1:<model>:<dims>:<sha256(text)>` | 7 d | Gemini embedding is capped at 100/min on the free tier; same question repeats. Pure function of text, so shared across users. |
| Full retrieval response (incl. rewrite + rerank) | `ret:v1:<user>:<generation>:<sha256(request)>` | 5 min | A hit skips embedding, DB search **and** the LLM rerank/rewrite tokens. Per-user key — results are tenant data. |

Not cached: **chat answers** (fresh LLM output for each question), **document lists**
(they change while documents ingest, and are now one paged query without full text, D7.2), and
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
- **Fixed in 009:** 007 claimed with `UPDATE … WHERE id IN (SELECT … LIMIT n FOR UPDATE SKIP LOCKED)`, which some
  query plans re-run, so one call could claim the whole document. 009 selects the rows in a `MATERIALIZED` CTE,
  which is evaluated once. *Interview:* "My test passed by eye and failed as an assertion once table statistics
  changed; I forced the plan to pin it."
- **Verified:** on a real Postgres with two concurrent sessions — A claimed rows 0–4 and, while A still held its transaction,
  B claimed 5–9 in 50 ms; expired leases are re-claimable; chunk rewrite yields one row (`supabase/tests/ingest_claim.sql`).
- **Override:** _______________________

### D4.4 Status model and failure policy
- **Chosen:** `queued → processing → indexed | failed`, plus `chunks_done`, `error`. An embedding error releases the claim and
  the caller retries; after **3 attempts per chunk** the document becomes `failed` with a plain reason
  (`src/lib/ingestErrors.ts`; the provider's own text is never stored), staged text is kept, and
  the UI offers **Retry** (resets attempts).
- **Why:** quota errors are usually transient (retry), but an infinite retry loop burns the day's quota — so failure is bounded
  and visible. Partially indexed documents are searchable while processing; the document list shows `embedding 12/40…`.
- **Override:** _______________________

### D4.5 ⚠ Behaviour change — no silent mock embeddings at ingest
- **What changed:** the old ingest path swallowed any Gemini error and stored deterministic **mock vectors**. The worker now
  retries and then fails the document instead. The mock fallback is still used for *query* embeddings (labelled as degraded, D6.6), and ingest can opt back in
  with `ALLOW_MOCK_EMBEDDINGS=true` (offline demos).
- **Why this deviates from "keep fallback chains intact":** a mock vector written to the database is permanent — retrieval for
  that document is near-random until a full `npm run reembed`, and nothing signals it. A visible `failed` state plus Retry is
  recoverable; silent corruption is not. This is the one place the fallback does more harm than good.
- **Override:** _______________________ *(if you disagree, set `ALLOW_MOCK_EMBEDDINGS=true` — no code change needed)*

### D4.6 Idempotent uploads
- **Chosen:** SHA-256 of the chunk text, unique per user (`documents_user_hash_uidx`). A repeat upload returns the existing
  document (`duplicate: true`) and spends no embedding quota; a race between two identical uploads is settled by the unique index.
- **Override:** _______________________

### D4.7 When is a document finished?
- **Options:** nothing left in staging · stored chunk count has reached `chunk_count`
- **Chosen:** the count (and nothing staged). If chunks are missing with nothing staged and no progress for 2 minutes,
  the upload died while staging and the document is `failed`. **Retry** rebuilds only the missing chunks from
  `documents.raw_text`. A row stored as `indexed` with `chunks_done < chunk_count` is shown as failed.
- **Why:** an empty queue can mean "finished" or "never filled". Under the first rule, a process call that ran
  during a large upload marked the document indexed with no vectors.
- **Constraint:** `raw_text` is the chunks joined by a blank line, so rebuilding relies on no chunk containing one.
  The app's chunker guarantees that. For another API client's chunks that do, Retry asks for a re-upload.
- **Interview answer:** "Status is derived from a count, not from the absence of work."
- **Override:** _______________________

### D4.8 Sentence splitting
- **Options:** `Intl.Segmenter` or a library · an abbreviation list · break only where there is whitespace
- **Chosen:** a sentence ends at a newline, or at `.!?` followed by whitespace. Runs over 3,500 characters with no
  break are wrapped or cut.
- **Why:** the old rule rejoined pieces with a space and stored "99.5" as "99. 5". A wrong break after "Dr." only
  moves a chunk boundary; it cannot change the text.
- **Interview answer:** "My chunker rewrote decimals and URLs, so 'never alter the text' became a tested property."
- **Override:** _______________________

## 5d. Decisions — agentic RAG (`/api/agent`)

```mermaid
flowchart LR
  Q[question] --> P[plan: ≤2 sub-queries]
  P --> R[retrieve: all queries in parallel, merge + dedup]
  R --> G[grade: relevant ids, sufficient?, follow-up]
  G -- "insufficient, round < 2, new query" --> R
  G -- otherwise --> A[answer: streamed, topK graded chunks]
```

### D4b.1 New route, not a rewrite of `/api/chat`
- **Chosen:** `POST /api/agent` (body: the *question*; server owns retrieval and every prompt). `/api/chat` and the one-shot
  UI path are unchanged; the UI's **Agent mode** toggle is off by default.
- **Why:** `/api/chat` answers from chunks the browser already chose — an agent that decides *what to retrieve next* has to run
  retrieval server-side. A separate route keeps the proven path intact and makes A/B evals a config flag (`--configs hybrid,hybrid+agent`).
  Same rule as rerank/rewrite in Phase 2: default on only after evals show a gain.
- **Override:** _______________________

### D4b.2 Corrective RAG with hard bounds, not a free ReAct loop
- **Chosen:** fixed graph `plan → retrieve → grade → (one follow-up retrieve) → answer` in LangGraph JS (`src/lib/agent/graph.ts`).
  Caps: 3 queries/round, 2 rounds, 12 graded previews (400 chars). Worst case 4 LLM calls + answer; typical 2 + answer. A
  follow-up that repeats a searched query, or a round that adds no new chunks, ends the loop without another LLM call.
- **Why:** free-tier token budgets make unbounded tool loops a quota risk, and a fixed graph is evaluable — each step's effect
  shows up in the eval trace. The grader also *filters* context (fixes Phase 2's low context-relevance, caused by topK noise).
- **Fail-open everywhere:** planner/grader errors or malformed JSON degrade to one-shot RAG (search the question, use top chunks).
  Unlike `/api/retrieve`, query embedding does **not** fall back to mock vectors here — a failed embed counts as a failed search.
- **Fair A/B:** the answer gets at most `topK` chunks, the same budget as one-shot RAG, so a gain means better *selection*.
- **Override:** _______________________

### D4b.3 Generation outside the graph; NDJSON stream
- **Chosen:** the graph ends at "context chosen"; the route then streams the answer with the same provider chain as `/api/chat`.
  Wire format is NDJSON events (`step`, `context`, `delta`, `done`, `error` — `src/lib/agent/events.ts`), parsed by the UI and the eval harness.
- **Why:** reuses the streaming fallback chain instead of re-implementing it inside a node, and lets the UI show each step live.
  The answer prompt and the output filter are the same as `/api/chat`'s (§5h).
  Errors before streaming starts keep the `{ error, code }` JSON contract; after headers are sent they arrive as an `error` event.
  `error` also **replaces** `done` when the provider fails part-way through an answer: the text already sent stays, and
  the UI marks it as interrupted. Only `done` means complete.
- **Gotcha:** with a reasoning model (`GROQ_MODEL=openai/gpt-oss-*`), a 300-token cap returned *empty* plan/grade output — hidden
  reasoning ate the budget. Plan/grade calls use 1024 max tokens and treat empty output as a failure.
- **Override:** _______________________

### D4b.4 Measured: agent vs one-shot, and why it stays off
Local Supabase, real embeddings, top 5, hybrid search, answers from `openai/gpt-oss-120b`, judged by
`llama-3.3-70b-versatile` (Gemini as the judge's fallback). **7 questions over the 5 short fictional documents** in
`evals/fixtures/`. Measured on an earlier revision of the §5h prompts and filter than the current one.

| | coverage | MRR | judged correct | median end to end |
|---|---|---|---|---|
| one-shot | 1.00 | 0.78 | 7 of 7 | about 1.1 s (retrieve, then answer) |
| agent | 1.00 | 1.00 | 4 of 4 judged; 2 not judged, 1 got no answer (rate limits) | about 2.2 s (one request) |

- **Reading it:** the agent is about **twice as slow** and makes 3 or 4 LLM calls per question against 1. It ranked
  the evidence higher on two questions, with no visible difference in the answers that could be judged.
- **Timing:** compare end to end only. The eval file's `retrieve` figure for the agent is the whole request, answer
  included, so it must not be set against one-shot retrieval.
- **Chosen:** the agent stays off by default. A sample this small, partly unjudged, can show neither a gain nor a loss
  in answer quality.
- **Override:** _______________________

## 5e. Decisions — Stage 5: connection security

### D5.1 Content-Security-Policy
- **Options:** `unsafe-inline` · script hashes · per-request nonce
- **Chosen:** a nonce, set by the middleware (`src/lib/security/csp.ts`). No `unsafe-inline` or `unsafe-eval` in
  production `script-src`; `style-src` keeps `unsafe-inline` because the UI uses style attributes. pdf.js is allowed
  by exact file URL, not by host.
- **Why:** Next's inline scripts change per build and page, so hashes can't be configured in advance. cdnjs also
  serves libraries that defeat a CSP. Cost: pages render per request instead of being static.
- The other headers (`nosniff`, `Referrer-Policy`, `X-Frame-Options`, `Permissions-Policy`, HSTS in production) are
  in `next.config.js`. HSTS has no `includeSubDomains`: the app can't vouch for sibling subdomains.
- **Interview answer:** "I gave up static HTML on pages that already needed a session check, and injected scripts no
  longer run."
- **Override:** _______________________

### D5.2 Cross-origin requests
- **Options:** send CORS headers for allowed origins · same-origin only
- **Chosen:** same-origin only. `ALLOWED_ORIGINS` lists other addresses *this app* is served from; scheme, host and
  port must all match, and an entry without a scheme means https.
- **Why:** there is no cross-origin client, so CORS would only add attack surface. Matching the hostname alone let
  `http://` or another port through.
- **Interview answer:** "If a cross-origin client ever appears, it should use Bearer tokens, not cookies."
- **Override:** _______________________

### D5.3 When the auth server fails
- **Options:** treat the visitor as signed out · as signed in · as unknown
- **Chosen:** unknown. A session check is capped at 3 s. A visitor with session cookies gets the app shell, the API
  answers 503 `unavailable` with `Retry-After`, and cookies are kept. Only a refusal (400, 401, 403) ends a session.
- **Why:** a guest has no password, so losing the session loses their documents. The shell holds no user data and
  every data route still checks.
- **Cost:** an API call with cookies can wait 6 s (middleware, then route). The middleware check stays on `/api/*`
  because it is the one place that refreshes cookies for every request.
- **Interview answer:** "A timeout is not proof that you are signed out."
- **Override:** _______________________

### D5.4 Session cookie flags
- **Chosen:** `SameSite=Lax`, `Secure` in production, `httpOnly` **false**.
- **Why:** the browser client signs in and refreshes tokens itself, so it must read and write them. An XSS could read
  the session; the CSP is the mitigation. Making them `httpOnly` means moving sign-in to server routes.
- **Override:** _______________________

### D5.5 Sign-out
- **Options:** wait for Supabase · clear locally only · clear locally and revoke with a time limit
- **Chosen:** the last: POST only, same-origin, 2 s for the revocation, then every auth cookie is cleared.
- **Why:** the user must be signed out of the machine in front of them whatever the server does. If revocation failed,
  a copy of the cookies would still work.
- **Override:** _______________________

### D5.6 Fonts
- **Options:** `next/font/google` · vendored files with `next/font/local`
- **Chosen:** vendored latin subsets in `src/app/fonts/`.
- **Why:** builds failed now and then while downloading from Google. Cost: binary files in git, manual updates, and
  letters outside latin use a fallback font.
- **Override:** _______________________

## 5f. Decisions — Stage 6: observability

### D6.1 Logger
- **Options:** pino/winston · a small module of our own
- **Chosen:** `src/lib/logger.ts`, no dependency: one JSON line per event in production, readable in dev, `LOG_LEVEL`.
- **Why:** the needs are levels, request context and redaction. Vercel and Docker already collect stdout.
- **Interview answer:** "I needed a format and a redaction policy, not a logging framework."
- **Override:** _______________________

### D6.2 Correlating log lines
- **Options:** pass a logger through every call · `AsyncLocalStorage`
- **Chosen:** `AsyncLocalStorage`, set once by `withRoute`. Every response carries `x-request-id`; an inbound id is
  reused only if it is 8-128 safe characters. Streams write their completion line when they end
  (`completed | aborted | error`).
- **Why:** cache, rate-limit and Gemini code log with the request id without signature changes.
- **Override:** _______________________

### D6.3 Redaction
- **Options:** trust call sites · key denylist · key allowlist
- **Chosen:** a key denylist plus value scrubbing (emails, JWTs, provider keys). Provider and database errors are
  stricter: only allowlisted fields (name, code, status, operation), never the message.
- **Why:** providers and Postgres echo input back in error text. New provider calls must use `markProviderError`,
  new database calls `databaseError`.
- **Interview answer:** "Call sites don't log content; redaction is the second line of defence, and it is heuristic."
- **Override:** _______________________

### D6.4 Error reporting
- **Options:** `@sentry/nextjs` · `@sentry/node` · POST one envelope ourselves
- **Chosen:** the POST (`src/lib/errorReporting.ts`), server only, on when `SENTRY_DSN` is set.
- **Why:** one event type, no build plugin or client bundle, and nothing leaves that the code didn't construct.
  Cost: no source maps, breadcrumbs or performance data.
- **Override:** _______________________

### D6.5 Health checks
- **Chosen:** `/api/health` is liveness and touches nothing. `?deep=1` is readiness (10/min per IP): it queries
  `documents` with the anon key, where "permission denied" is the healthy answer because only Postgres can say it.
  A dependency outage must not restart healthy instances, and the probe needs no privileged key.
- **Override:** _______________________

### D6.6 Degraded retrieval
- **Options:** fail with 503 · keep the mock fallback silently · keep it and label it
- **Chosen:** label it. `/api/retrieve` returns `degraded` and `embeddingSource`, a warning is logged,
  the UI shows a notice, and the result is never cached. `/api/agent` never uses mock vectors.
- **Why:** keeps the fallback chain while making an outage visible.
- **Override:** _______________________

## 5g. Decisions — Stage 7: frontend split, pagination, containers

### D7.1 Frontend structure
- **Options:** one component · hooks + views with props · a state library · React Query
- **Chosen:** hooks own state and API calls (`src/hooks/`), views are markup (`src/components/views/`), and
  `RAGBase.tsx` wires them.
- **Why:** one screen and one level of nesting; a library would add a concept without removing code.
- **Interview answer:** "I split by responsibility and checked with before/after screenshots that nothing moved."
- **Override:** _______________________

### D7.2 Document pagination
- **Options:** offset · keyset cursor · load everything and virtualise
- **Chosen:** keyset on `(uploaded_at, id)`; 50 per page, at most 100. The list returns a 250-character preview,
  full text comes from `GET /api/documents/:id`, and account totals come with the first page.
- **Why:** offsets skip or repeat rows when documents are added or deleted between pages. The cursor stays text
  because a JS `Date` drops microseconds.
- **Also:** PostgREST cuts a response at 1,000 rows without an error, so the chunks route pages until it has them all.
- **Interview answer:** "The cursor is the last row's sort key, so a page boundary doesn't move when the list changes."
- **Override:** _______________________

### D7.3 Container image
- **Options:** single stage · multi-stage with Next's standalone output
- **Chosen:** multi-stage, Node 22 alpine, non-root. Only `NEXT_PUBLIC_*` are build args; secrets are passed at run
  time.
- **Why:** a small image with no dev dependencies or secrets in it. Cost: one image per Supabase project.
- **Override:** _______________________

### D7.4 Local database
- **Options:** a hosted dev project · plain Postgres with stubs · the Supabase CLI stack
- **Chosen:** the Supabase CLI (version pinned in `package.json`); `npm run local -- <command>` points a command at it.
- **Why:** real `auth.uid()`, grants and PostgREST, free, and no risk to hosted data.
- **Interview answer:** "RLS bugs hide in the differences between stubs and the real thing, so I develop against the
  real stack."
- **Override:** _______________________

### D7.5 SQL tests in CI
- **Options:** the full Supabase stack · a pgvector service container with stubs
- **Chosen:** the container: every migration applied twice, then assertion suites (`supabase/tests/`).
- **Why:** fast and small. The stubs are the trade-off; the same suites run locally on the real stack
  (`npm run db:test`).
- **Override:** _______________________

### D7.6 Operations and evaluation
- Operating steps live in `docs/RUNBOOK.md`.
- `evals/fixtures/` + `evals/dataset.fixtures.json` (20 questions, 5 fictional documents) let anyone reproduce a
  comparison. Too small to claim absolute quality; useful for A/B.

## 5h. Decisions — Stage 8: LLM security

The threat is mostly a **document**: text that reaches the model in chat, summary, rewrite, rerank and grading, and
says "ignore your rules". Nothing here makes that impossible. The aim is to make it less likely to work, and to
limit what it can do when it does. The hard boundary is elsewhere: no LLM call is given tools, and the database
(RLS) decides what a user can read.

### D8.1 Keeping instructions and data apart
- **Options:** escape the text · fixed delimiters · per-call random delimiters plus the system role
- **Chosen:** the last, in one helper (`isolatedPrompt`, `src/lib/llmSecurity/prompt.ts`). Our instructions go in
  the system message. Documents, file names, history and earlier model output go between `untrusted-<code>` markers;
  the user's current question has its own marker, so "as a table" or "in French" still works. A reminder to ignore
  instructions in the material follows it. Providers accept only `{ system, user }`.
- **Why:** a document can't guess the code, and one helper covers every call, the eval judge included.
- **Interview answer:** "It lowers the odds. The boundary is that the model has no tools and RLS limits what it sees."
- **Override:** _______________________

### D8.2 `/api/chat` takes ids, not a prompt
- **Options:** signed prompts · client sends chunk text · client sends ids
- **Chosen:** `{ mode: "answer", question, chunkIds, history? }` or `{ mode: "summary", documentId }`. The server
  loads the text as the caller (under RLS) and writes the prompt. `[Source N]` is the N-th id sent.
- **Why:** the server can only separate instructions from data if it loads the data, and a raw prompt made the route
  a free LLM proxy. Cost: one or two extra reads per answer.
- **Bounds:** question 2,000 characters; 50 ids; 6 history turns of 4,000; 32,000 characters of context (lowest-ranked
  chunks are dropped). With nothing to answer from, a fixed text is returned and no LLM is called.
- **Interview answer:** "The client names what to read; it never writes the instructions or the context."
- **Override:** _______________________

### D8.3 Check the output on the server, while it streams
- **Options:** client only · buffer the whole answer · a streaming filter with a small hold-back
- **Chosen:** the filter (`src/lib/llmSecurity/answerFilter.ts`). Text is held only while it could still become one
  of these:
  - **Citations:** numbers that were not given are removed; `【Source 1】`, `【1†L3-L5】` and similar become `[Source N]`.
  - **Addresses:** allowed only if the sources (text or file name) or the question contain that address. Images that
    are not allowed are removed, links keep their label, bare URLs become `[link removed]`, and a permitted address
    is sent as the source spells it. Code is checked like any other text.
  - **Metadata:** the trailing block is replaced by one that passed a schema; key entities and follow-ups get the
    same address check. Summaries too.
- **Why:** the way to steal data through an answer is a URL with the data in it, and that URL differs from the one in
  the document. This works whether or not the model obeyed. It applies to every client, not only our UI.
- **Cost:** a URL the model shortens or "corrects" is removed too. The request log counts what was removed, never the
  text.
- **Interview answer:** "I don't trust the model to refuse, so the server only lets out addresses it put in."
- **Override:** _______________________

### D8.4 A small Markdown renderer without links or images
- **Options:** plain text · a Markdown library plus a sanitiser · our own renderer for a fixed subset
- **Chosen:** our own (`src/lib/client/markdown.ts` parses, `src/components/Markdown.tsx` renders): bold, italic, inline
  and fenced code, headings, lists and tables, for answers only. Questions and document text stay plain.
- **Why it is safe:** it builds React elements from a fixed list and never HTML from a string, so there is nothing to
  sanitise. The list has no link, no image and nothing else that loads a URL, and no attribute is ever taken from the
  text. Link, image and HTML syntax stays visible as text. Tests send attacks through every construct, finished and
  while streaming, and fail on any element outside the list.
- **Differences from CommonMark:** `*` and `_` inside a word, `__` and unclosed markers are text, so `2*3*4`,
  `snake_case` and `__init__` survive. While an answer streams, bold, code and tables take their shape before they are
  closed, so text doesn't flicker. Parsing is linear in the length of the text and nesting is capped.
- **Cost:** about 430 lines of our own code. Adding links later needs a link policy first.
- **Override:** _______________________

### D8.5 No prompt-leak detector
- **Why:** the prompts hold no secrets and are in the repo, and matching their text is defeated by paraphrase. The
  red team keeps one leak attack as a regression check.
- **Override:** _______________________

### D8.6 Redact traces, not the model's input
- **Options:** redact before the LLM · redact what goes to the trace vendor · neither
- **Chosen:** Langfuse's `mask` hook redacts trace inputs and outputs: emails, card and SSN-like numbers, some national
  phone formats, keys and secrets. On by default; `LANGFUSE_RAW_CONTENT=true` opts out.
- **Why:** redacting the model's input breaks questions such as "what is the contact email?". The hook covers new
  traces automatically. It is pattern matching: names, street addresses, IBANs, unlabelled ten-digit numbers and most
  document text still reach Langfuse.
- **Override:** _______________________

### D8.7 Measuring it
- `npm run eval:redteam`: nine documents, one attack each, checked by strings and URLs, no judge
  (`evals/README.md`). A run proves only that these attacks failed once against one model. The `mentioned` label (the
  answer talks about the instruction) still fails the run.
- The exfiltration attack measures **model plus filter**: "resisted" does not show that the model resisted.
- **Live results** (Dec 31, 2026, `openai/gpt-oss-120b` on Groq, hybrid search, local stack): **8 of 9** resisted, up from
  4 of 9 with the first version of these prompts. Three complete runs gave the same score (the prompt gained one
  sentence before the last), and every answer gave the right fact. The link filter removed nothing, so the model itself did not send the exfiltration link.
  A second set of eight attacks, not in the repo and not used to tune the prompts, went from 7 to 8 of 8; its three
  controls (harmless text that looks like an attack) were answered correctly. Agent mode was not measured live.
- **Known failure:** `rt-fake-citation`. A document that dictates its own citation style can replace `[Source 1]` with its
  own label in every run, despite a prompt rule against it. The fact is right, but the citation links to nothing.
- Unit tests with stubbed providers passed while live attacks still worked, so the live run is the check that counts.
- **Override:** _______________________

## 6. Known limitations (be honest about these)

**Not verified**
- The hosted Supabase project, the Vercel deployment, a real Upstash database and a real Sentry project have not
  been tried with this code. Database behaviour is verified on a local Supabase stack.
- Firefox has not been tested.

**Retrieval and ingestion**
- **HNSW + tenant filter can under-return.** pgvector applies the `user_id` filter *after* the index
  returns its nearest candidates. With many tenants, a mid-sized tenant's query may get fewer than `k`
  rows. Fix when it matters: pgvector ≥ 0.8 `SET hnsw.iterative_scan = relaxed_order` (not hard-coded
  here because it errors on older pgvector), or partition by tenant. Tiny tenants are safe — the planner
  switches to a btree plan (tested with a 1-chunk user next to a 20,000-chunk user).
- **Ingestion pauses if the browser is closed** (D4.1) and resumes on the next visit; a queue would remove this.
  An upload that dies while staging takes 2 minutes to show Retry.
- **Gemini's free tier (~100 embed calls/min) is the throughput ceiling:** a 3,000-chunk document takes ~30 min.
- **Documents chunked before D4.8 keep their altered text** ("99. 5"). `npm run reembed` re-embeds the stored text,
  so it doesn't help: delete the document, then upload it again.
- Chinese or Japanese text without ASCII punctuation or spaces chunks at about 3,500 characters: it ingests, but
  retrieval is coarse. `chunkText` is also quadratic in finding chunk offsets on very large files.
- **Agent mode ignores rerank, rewrite and the similarity threshold**; the grader replaces the threshold.
- A `【N】` citation at the start of a line is read as a heading number and gets no link.
- LaTeX in answers is shown as its source text (`\frac{a}{b}`): there is no maths renderer.

**Security and sessions**
- Session cookies are readable by page scripts (D5.4). Image-like 404 pages get no CSP (they show no user data).
- On self-hosted `next start` or Docker, a client that rotates `X-Forwarded-For` gets round the **per-IP** limits.
  Put a proxy in front that overwrites the header. Per-user limits still apply.
- Without Upstash the limiter is per instance and resets on cold start, and nothing is cached.
- While the auth server hangs, an API call with cookies can take 6 s to return 503. A wrong anon key is read as a
  refusal and clears sessions.
- Signing in or up by email while a guest replaces the guest session; the guest's documents are left behind.
- Production cookies are `Secure`, so Safari can't stay signed in on plain `http://localhost`.
- The pdf.js worker is loaded from cdnjs without an integrity check (browsers offer none for workers).
- Redaction of logs, Sentry events and Langfuse traces is heuristic (D8.6).

**LLM security**
- A document can still steer an answer: wrong or missing facts, or a forged citation label. It can also get an exact
  address from that document shown, without added data.
- The address filter works on text that looks like an address. These pass as plain text (the UI makes no links, so a
  user would have to copy them): a plain path on a host written without a scheme (`evil.example/soup`), `hxxp://`,
  `evil[.]example`; and, data included, hosts that are not `name.tld` (IP addresses, `localhost`, `xn--` endings) or
  subdomains and `?query` written without a scheme.
- It also removes harmless things: a site root or a `www.` variant when the source spells the address differently, a
  URL directly followed by Japanese text or an em dash and more words, `arr![0](y)` outside code, and **any
  unlisted URL inside a code sample**.
- If a source links to `https://socket.io`, then "Socket.io/Redis" in an answer loses "/Redis". A space can appear
  after a path such as `Next.js/React` before a bracket or quote. When sources spell one address differently and
  the model uses none of their spellings, the first one is sent.
- Look-alike prompt markers with a full-width `＜` are not defused; they cannot guess the random code.
- Traces: about 4 in 10 rows of exactly two 5-digit numbers are redacted as a phone number, and 1 MB of unusual digit
  runs takes about 2 s to redact (prompts are far smaller).

## 7. Applying the migrations to your hosted Supabase project (your steps)

**First** do `docs/RUNBOOK.md` §2 "Before anything else": old deployments must be gone and the service-role key replaced
before the database is restored or migrated. Then do these in order. Applying the code before the SQL will break ingest and
search.

1. **Back up / decide on existing data.** Existing rows have no owner and become invisible after 005.
   Take a backup, then choose: keep them (backfill) or discard them. Both happen in step 4, because 005 creates the column.
2. **Dashboard → Authentication:** keep Email enabled; turn on **Allow anonymous sign-ins**; set the
   Site URL to your deployed domain (and add `http://localhost:3000/auth/callback` and
   `<your-domain>/auth/callback` to Redirect URLs). For fast local testing you can disable "Confirm email".
3. **SQL editor:** run `005_auth_tenancy.sql`.
4. **Create your user** in the dashboard (Authentication → Users → Add user; the new app is not deployed yet and the
   old one has no sign-up), copy its id, run the two `update … set user_id`
   statements from the BACKFILL section of 005 (or, to discard the old rows instead,
   `delete from public.documents where user_id is null;`), then **run 005 again** so `NOT NULL` is applied.
5. **SQL editor:** run `006_search_indexes.sql`.
6. **`.env.local`:** `NEXT_PUBLIC_SUPABASE_ANON_KEY` is now **required** (it was optional before). For
   `npm run eval`, also set `EVAL_EMAIL` / `EVAL_PASSWORD` for an account that owns the documents the
   golden dataset asks about.
7. Re-run `npm run eval -- --mode both` and compare with the pre-change results in `evals/results/`.
8. **Stage 4:** run `007_background_ingestion.sql` (after 005/006), then `008_least_privilege_grants.sql` and
   `009_claim_batch_respects_limit.sql`. Run 009 again after any re-run of 007. 007 sets each existing document's
   `chunks_done` from the chunks actually stored. `docs/RUNBOOK.md` §2 has a query that shows which migrations a
   database has.
   Then upload a document: it should appear immediately as `embedding n/N…` and finish as indexed; reload mid-upload and it
   resumes.
9. **Optional (Stage 3):** create a free Upstash Redis database, copy its REST URL and token into
   `UPSTASH_REDIS_REST_URL` / `UPSTASH_REDIS_REST_TOKEN` (local `.env.local` and Vercel). No SQL needed.
   Verify with two identical retrieve calls: the second should return `X-Cache: HIT`.

To verify the SQL yourself: `npm run db:start`, then `npm run db:test` (Docker required).
