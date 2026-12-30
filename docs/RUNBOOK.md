# RAGBase runbook

Operating notes. Design reasoning is in `docs/ARCHITECTURE.md`.

**What has been verified:** every `npm`, `docker compose`, `curl` and SQL command below was run against
the local stack. Steps in the Supabase, Vercel, Groq, Google and Upstash **dashboards** (and anything
against a hosted project) are marked _(hosted, not verified here)_.

## 1. Environments

| | App | Database / Auth | Config comes from |
|---|---|---|---|
| Local | `npm run dev:local` or Docker | Supabase CLI stack on 54321 (API) / 54322 (Postgres) | `npm run local` wrapper; LLM keys from `.env.local` |
| Preview | Vercel preview deployment _(hosted)_ | a separate Supabase project is recommended | Vercel "Preview" env vars |
| Production | Vercel production, or the Docker image | hosted Supabase project | Vercel "Production" env vars / `docker run -e` |

Variables are listed in `.env.example`. `NEXT_PUBLIC_*` values are compiled into the bundle: changing
one needs a **rebuild/redeploy**, not just a restart.

### Local

```bash
npm ci
npm run db:start        # Docker must be running; applies all migrations on first start
npm run dev:local       # http://localhost:3000 — add `-- -p 3103` for another port
npm run db:test         # RLS + ingestion assertions (rolled back, leaves no data)
npm run db:stop         # keeps the data; the next db:start restores it
npm run db:reset        # DELETES all local data and re-applies every migration
```

`npm run local -- <command>` runs any command against the local stack. It sets the variables in the
process environment, which wins over `.env.local`, and blanks the Upstash ones.

### Docker (production build against the local stack)

```bash
npm run local -- docker compose --env-file .env.local up --build -d   # APP_PORT=3103 to change the port
docker compose logs -f app
docker compose down
```

Without `--env-file .env.local` the container has no LLM keys (drop the flag if the file does not exist).

For a hosted project, build with its public values and pass secrets at run time only:

```bash
docker build -t ragbase \
  --build-arg NEXT_PUBLIC_SUPABASE_URL=https://<ref>.supabase.co \
  --build-arg NEXT_PUBLIC_SUPABASE_ANON_KEY=<anon key> .
docker run -p 3000:3000 -e GEMINI_API_KEY -e GROQ_API_KEY \
  -e ALLOWED_ORIGINS=https://your.domain ragbase
```

`ALLOWED_ORIGINS` is required outside Vercel: in production the API rejects browser requests from
origins it does not know (403), including `localhost`. Give the exact origin the browser shows, with
scheme and port: a production build at `http://localhost:3000` (Docker or `npm start`) needs
`ALLOWED_ORIGINS=http://localhost:3000`. `docker-compose.yml` sets this from `APP_PORT`.

**Safari and local production builds:** production session cookies are marked `Secure`, so Safari will
not keep you signed in over plain `http://localhost`. Use Chrome for local production testing, or
`npm run dev:local`. Deployed sites are served over https and are unaffected.

## 2. First deploy and migration order

_(hosted, not verified here; the SQL itself is tested from scratch locally and in CI)_

1. Create the Supabase project. Under Authentication: keep Email on, enable **anonymous sign-ins**, set
   the Site URL and add `<your-domain>/auth/callback` to Redirect URLs.
2. In the SQL editor run, in order, every file in `supabase/migrations/`:

   | File | Adds |
   |---|---|
   | 001 – 004 | tables, pgvector, grants |
   | 005 | auth ownership columns + Row Level Security (**manual backfill**, below) |
   | 006 | HNSW and full-text indexes, search functions |
   | 007 | background ingestion (staging table, claim function) |
   | 008 | removes TRUNCATE/REFERENCES/TRIGGER from the API roles |
   | 009 | fixes the ingestion claim so it honours its batch size |

3. **005 backfill** (only if the project already has rows from before auth): they are invisible until
   owned. Sign up once, then run `update public.documents set user_id = '<uuid>' where user_id is null;`
   and the same for `public.chunks`, and run 005 again so `NOT NULL` applies. Or delete them.
4. Set the environment variables in Vercel and deploy. Migrations go **before** the code that needs them.

A project already on 007 needs only 008 and 009. Check what a database has:

```sql
select to_regclass('public.ingest_chunks') is not null as m007,
       not has_table_privilege('authenticated','public.documents','truncate') as m008,
       pg_get_functiondef('public.claim_ingest_batch'::regproc) ilike '%materialized%' as m009;
```

## 3. Restoring a paused Supabase project

Free projects are paused after a period of inactivity. The symptom is that sign-in and every data route
fail while the app itself still loads.

1. _(hosted)_ Dashboard → the project → **Restore**. Wait until it reports healthy. If the dashboard no
   longer offers a restore, download the backup it offers and load it into a new project.
2. Check Auth answers: `curl "$SUPABASE_URL/auth/v1/health" -H "apikey: $NEXT_PUBLIC_SUPABASE_ANON_KEY"`
   should return HTTP 200 with a GoTrue version.
3. Run the migration check above. If a new project was created, apply all migrations and update the URL
   and keys everywhere, then redeploy.

## 4. Key rotation

Create the new key, update it everywhere it is used, redeploy, confirm, **then** revoke the old one.
_(dashboard steps, not verified here)_

| Key | Where it is used | Note |
|---|---|---|
| `GROQ_API_KEY`, `GEMINI_API_KEY` | host env, local `.env.local` | restart / redeploy |
| Supabase anon key | host env (build time), local `.env.local` | rebuild required |
| Supabase service-role key | local `.env.local` only (`npm run reembed`) | must not be on the host at all |
| `UPSTASH_REDIS_REST_TOKEN` | host env | until updated, limits fall back to in-memory and caching errors are ignored |
| Langfuse keys | host env | tracing is off without them |

If a secret was committed or exposed, rotate first and clean up afterwards; removing it from git history
does not make it safe again.

## 5. Quota exhaustion (free tiers)

| Symptom | Cause | Action |
|---|---|---|
| Answers come from Gemini or the fallback text | Groq daily token budget for the model is spent | set `GROQ_MODEL` to another model (budgets are per model) and restart, or wait for the reset |
| Ingestion slows, then documents fail | Gemini embedding rate limit | wait, then press Retry on the document |
| Search results look random | query embedding fell back to mock vectors (silent) | check `GEMINI_API_KEY` / quota; Langfuse `embed-query` shows `mock-fallback` |
| 429 `rate_limited` | the app's own per-minute or daily limits | wait `Retry-After`; `DAILY_CHAT_LIMIT` raises the chat budget |

If chunks were **stored** with mock vectors (`ALLOW_MOCK_EMBEDDINGS=true`), replace them once Gemini works:

```bash
npm run reembed -- --dry     # counts, writes nothing
npm run reembed              # needs SUPABASE_SERVICE_ROLE_KEY and GEMINI_API_KEY
```

Cached retrieval responses (with Redis) expire within 5 minutes.

## 6. Stuck ingestion

The browser drives ingestion, so a closed tab pauses it; opening the app resumes it. If a document stays
`queued`/`processing`, or is `failed`:

```sql
select id, name, status, chunks_done, chunk_count, error, updated_at
  from public.documents where status <> 'indexed' order by updated_at;

select document_id, count(*) as staged, max(attempts) as max_attempts, max(claimed_at) as last_claim
  from public.ingest_chunks group by 1;
```

- `failed`: fix the cause in `error` (usually the Gemini key or quota), then press **Retry** in the UI
  (or `POST /api/ingest/<id>/process?retry=1` as the owner). Retry resets the attempt counters.
- `processing` with a recent `last_claim`: a worker holds a lease; it expires after 120 s on its own.
  To release it immediately:
  `update public.ingest_chunks set claimed_at = null where document_id = '<id>';`
- Beyond repair: delete the document (staging rows cascade) and upload it again.

## 7. Rollback

- **App** _(hosted)_: in Vercel, promote the previous production deployment. In git, `git revert` the
  change; do not rewrite published history. Docker: run the previous image tag (tag images by commit).
- **Database**: migrations are forward-only; there are no down scripts. Undo with a new numbered
  migration. 008 and 009 are compatible with older app code, so an app rollback needs no database change.
  Rolling the app back to a version from before 005 is not possible without disabling RLS; do not.
- Take a backup before running a migration on a project with data you care about.

## 8. Troubleshooting builds

- **`next build` fails while fetching a font** (`An error occurred in next/font`, for example
  `TypeError: Cannot read properties of null` in `src/app/layout.tsx`, or a failed Google Fonts fetch):
  the fonts are downloaded at build time, so a network blip fails the build. Run the build again. If it
  keeps failing, check that the build machine can reach `fonts.googleapis.com` and `fonts.gstatic.com`.
- **Pages load without CSS in dev:** `npm run build` ran while `npm run dev` was up. Stop the dev server
  and use `npm run dev:clean`.
- **Docker build stops with "Build args ... are required":** run it through `npm run local --`, or pass
  both `--build-arg NEXT_PUBLIC_SUPABASE_*` values.
- **Signed in, but every page redirects to `/login` in Docker:** the browser's Supabase URL and the
  server's `SUPABASE_URL` have different first host labels, so they look for differently named session
  cookies. See the note in `docker-compose.yml`.
