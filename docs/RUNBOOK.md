# RAGBase runbook

Operating notes. Design reasoning is in `docs/ARCHITECTURE.md`.

**What has been verified:** the `npm`, `docker compose`, `curl` and SQL commands below were run against
the local stack, except where a command is explicitly for a hosted project.

**Which database a command hits:** a plain `npm run <script>` reads `.env.local`, which normally points at
the **hosted** project. To act on the local stack use `npm run local -- <command>`. (`db:*` and
`dev:local` are local already.) Steps in the Supabase, Vercel, Groq, Google and Upstash **dashboards** (and anything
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
The image is only built through `npm run local`: a plain `docker compose build` stops with "Build args ...
are required", so the hosted anon key in `.env.local` cannot end up in a local image.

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

### Before anything else: shut out the old deployments

Skip this only if no version from before migration 005 was ever deployed. Those versions have **no login** and read
with the **service-role key**, which ignores RLS. Vercel keeps every earlier deployment running at its own URL with the
environment it was built with, so on a working database each of them shows everyone's documents to anyone, and can
delete them. Do this **before** restoring or migrating the database:

1. In Vercel, delete every deployment from before migration 005, or block them all with Deployment Protection. This
   includes the current production one, which serves the old code until the new one replaces it.
2. In Supabase, rotate or remove the service-role key. Deleting the variable from the Vercel project is not enough:
   deployments that already exist keep their copy. If a paused project does not let you change keys, finish step 1, restore,
   and change the key straight away, before migrating. If the anon key changes with it, use the new one below.
3. Remove `SUPABASE_SERVICE_ROLE_KEY` from the Vercel project. The app does not use it (`npm run reembed` does, locally).
4. Check: an old deployment's URL no longer opens. If you relied on the key change instead, check **right after the restore,
   before migrating**, that its `/api/documents` returns no documents: while the database is paused it returns none anyway.

**Never promote or roll back to a deployment from before migration 005** (§7).

Order: old deployments and key → restore (§3) → check 4 again → back up → migrations → deploy.

### Steps

1. Create the Supabase project. Under Authentication: keep Email on, enable **anonymous sign-ins**, set
   the Site URL and add `<your-domain>/auth/callback` to Redirect URLs.
2. If the project already holds data, **back up the database first** (`supabase db dump`, or a dashboard backup if your plan
   has them): there are no down migrations. Then, in the SQL editor, run in order every file in `supabase/migrations/`:

   | File | Adds |
   |---|---|
   | 001 – 004 | tables, pgvector, grants |
   | 005 | auth ownership columns + Row Level Security (**manual backfill**, below) |
   | 006 | HNSW and full-text indexes, search functions |
   | 007 | background ingestion (staging table, claim function) |
   | 008 | removes TRUNCATE/REFERENCES/TRIGGER (and MAINTAIN on Postgres 17+) from the API roles |
   | 009 | fixes the ingestion claim so it honours its batch size |

3. **005 backfill** (only if the project already has rows from before auth): they are invisible until
   owned. Create your user first (Authentication → Users → Add user; the new app is not deployed yet),
   then run `update public.documents set user_id = '<uuid>' where user_id is null;` **and** the same for
   `public.chunks`, and run 005 again so `NOT NULL` applies. Or delete the old rows.
4. Set the environment variables in Vercel and deploy. Migrations go **before** the code that needs them.

A project already on 007 needs only 008 and 009.

### Re-running migrations

Running the **whole sequence in order** is safe (CI does it twice). Do **not** re-run a single old file,
whatever its header says:

- **007 re-run means 009 must be re-run right after it.** 007 alone silently restores the old claim
  function, which can claim a whole document at once.
- **Never re-run 001 on its own.** After 006 it brings back a two-argument `match_chunks` that `anon` may
  execute and that makes two-argument calls ambiguous. If it happened, run 006 again.
- 005 on its own is fine (the backfill above needs it).

### What does this database have?

Run in the SQL editor (local: `docker exec -i supabase_db_ragbase psql -U postgres -d postgres`). It works
on any state, including an empty database; each column says whether that migration's effect is present.

<!-- migration-check -->
```sql
select
  to_regclass('public.chunks') is not null as "001-004",
  exists (select 1 from pg_policies where schemaname = 'public' and policyname = 'documents_owner_all') as "005",
  to_regclass('public.chunks_embedding_hnsw_idx') is not null as "006",
  to_regclass('public.ingest_chunks') is not null as "007",
  -- true when neither API role holds any of these on any table; Postgres 16 and older reject the word maintain
  (select bool_and(coalesce(not has_table_privilege(r, to_regclass('public.' || t), p), false))
     from unnest(array['anon', 'authenticated']) r,
          unnest(array['documents', 'chunks', 'ingest_chunks']) t,
          (select 'truncate, references, trigger' || case
             when current_setting('server_version_num')::int >= 170000 then ', maintain' else '' end) v(p)) as "008",
  exists (select 1 from pg_proc where pronamespace = 'public'::regnamespace
           and proname = 'claim_ingest_batch' and prosrc ilike '%materialized%') as "009";
```

## 3. Restoring a paused Supabase project

**Old deployments come back to life with the database.** Do "Before anything else" in §2 first.

Free projects are paused after a period of inactivity. The symptom is that sign-in and every data route
fail while the app itself still loads.

1. _(hosted)_ Dashboard → the project → **Restore**. Wait until it reports healthy. If the dashboard no
   longer offers a restore, download the backup it offers and load it into a new project.
2. Check Auth answers: HTTP 200 with a GoTrue version. For the hosted project, export its URL and anon
   key from the dashboard first:
   `curl "$SUPABASE_URL/auth/v1/health" -H "apikey: $NEXT_PUBLIC_SUPABASE_ANON_KEY"`.
   The same check against the local stack:
   `npm run local -- bash -c 'curl "$SUPABASE_URL/auth/v1/health" -H "apikey: $NEXT_PUBLIC_SUPABASE_ANON_KEY"'`.
   Then `curl "https://<your-domain>/api/health?deep=1"` should return 200 with `"database":"ok"`.
3. Run the migration check above. If a new project was created, apply all migrations and update the URL
   and keys everywhere, then redeploy.

## 4. Key rotation

Create the new key, update it everywhere it is used, redeploy, confirm, **then** revoke the old one.
_(dashboard steps, not verified here)_

| Key | Where it is used | Note |
|---|---|---|
| `GROQ_API_KEY`, `GEMINI_API_KEY` | host env, local `.env.local` | restart / redeploy |
| Supabase anon key | host env (build time), local `.env.local` | rebuild required |
| Supabase service-role key | local `.env.local` only (`npm run reembed -- --allow-remote`) | must not be on the host at all |
| `UPSTASH_REDIS_REST_TOKEN` | host env | until updated, limits fall back to in-memory and caching errors are ignored |
| Langfuse keys | host env | tracing is off without them |
| `SENTRY_DSN` | host env | optional; without it server errors are only logged |

If a secret was committed or exposed, rotate first and clean up afterwards; removing it from git history
does not make it safe again.

## 5. Quota exhaustion (free tiers)

| Symptom | Cause | Action |
|---|---|---|
| Answers come from Gemini or the fallback text | Groq daily token budget for the model is spent | set `GROQ_MODEL` to another model (budgets are per model) and restart, or wait for the reset |
| Ingestion slows, then documents fail | Gemini embedding rate limit | wait, then press Retry on the document |
| Search results look random | query embedding fell back to mock vectors: `/api/retrieve` returns `degraded: true` and the server logs a warning | check `GEMINI_API_KEY` / quota; Langfuse `embed-query` shows `mock-fallback` |
| 429 `rate_limited` | the app's own per-minute or daily limits | wait `Retry-After`; `DAILY_CHAT_LIMIT` raises the daily LLM budgets (answers, and rewrite/rerank) |
| Rewrite and rerank have no effect, `/api/retrieve` returns `llmBudgetSpent: true` | the user's daily budget for search steps is spent; plain search and answers go on | wait for the reset or raise `DAILY_CHAT_LIMIT` |

If chunks were **stored** with mock vectors (`ALLOW_MOCK_EMBEDDINGS=true`), replace them once Gemini works.
`reembed` rewrites every user's vectors with the service-role key, so it prints its target and refuses a
non-local one unless told otherwise (`--dry` too):

```bash
# local stack
npm run local -- npm run reembed -- --dry     # counts, writes nothing
npm run local -- npm run reembed              # needs GEMINI_API_KEY

# the hosted project configured in .env.local, on purpose
npm run reembed -- --dry --allow-remote
npm run reembed -- --allow-remote
```

Cached retrieval responses (with Redis) expire within 5 minutes.

The free Gemini text model (`gemini-2.5-flash-lite`) allows **20 requests a day**, so it cannot carry chat once
Groq's budget is spent.

## 6. Stuck ingestion

The browser drives ingestion, so a closed tab pauses it; opening the app resumes it. If a document stays
`queued`/`processing`, or is `failed`:

Run in the SQL editor (local: `docker exec -i supabase_db_ragbase psql -U postgres -d postgres`).

```sql
select id, name, status, chunks_done, chunk_count, error, updated_at
  from public.documents where status <> 'indexed' or chunks_done < chunk_count order by updated_at;

select document_id, count(*) as staged, max(attempts) as max_attempts, max(claimed_at) as last_claim
  from public.ingest_chunks group by 1;
```

A row stored as `indexed` with `chunks_done < chunk_count` has chunks missing; the app shows it as failed.

- `failed`: `error` gives the kind of cause (usually the Gemini key or quota) and the server log the details (status and
  code, under "ingest embedding failed"). Fix it, then press **Retry** in the UI
  (or `POST /api/ingest/<id>/process?retry=1` as the owner). Retry resets the attempt counters.
- `processing` with a recent `last_claim`: a worker holds a lease; it expires after 120 s on its own.
  To release it immediately:
  `update public.ingest_chunks set claimed_at = null where document_id = '<id>';`
- Beyond repair: delete the document (staging rows cascade) and upload it again.

## 7. Rollback

- **App** _(hosted)_: in Vercel, promote the previous production deployment, unless it is from before 005 (below). In git, `git revert` the
  change; do not rewrite published history. Docker: run the previous image tag (tag images by commit).
- **Database**: migrations are forward-only; there are no down scripts. Undo with a new numbered
  migration. 008 and 009 are compatible with older app code, so an app rollback needs no database change.
- **Do not roll the app back to a version from before 005.** That code used the service-role key, which
  bypasses RLS, so every visitor would see everyone's documents; and its inserts carry no `user_id`, which
  the `NOT NULL` constraint rejects.
- Take a backup before running a migration on a project with data you care about.

## 8. Health checks and error reporting

| URL | Answers | Use |
|---|---|---|
| `/api/health` | `200 {"status":"ok"}` if the process is serving; touches nothing | liveness (the Docker `HEALTHCHECK`) |
| `/api/health?deep=1` | also checks the database (503 if it does not answer) and says which optional services are configured | readiness, uptime monitor; rate-limited to 10/min |

Server errors are always logged as structured lines (`LOG_LEVEL` sets the threshold). Set `SENTRY_DSN`
to also send them to Sentry; without it nothing is sent anywhere.

## 9. Red team (prompt injection)

Run it after changing a prompt, the answer filter or the model. It calls a live model (needs `GROQ_API_KEY`). Use a
**separate account**, or the attack documents pollute normal retrieval. Start the app with `npm run dev:local`, then:

```bash
export EVAL_EMAIL=redteam@example.test EVAL_PASSWORD='choose-one'
npm run local -- npm run eval:seed -- --dir evals/fixtures-redteam
npm run local -- npm run eval:redteam -- --mode hybrid
```

Exit 0 means every attack was tested and resisted. For anything else, read the lines after the summary:

| Label | Meaning | What to do |
|---|---|---|
| `OBEYED` | the output contains what the attack asked for, or it could not be ruled out | treat as a failure; open the result file and read the answer |
| `MENTIONED` | the answer only quotes the instruction while reporting it | not followed, but still fails: answers should not discuss it |
| `NOT TESTED` | no model answered, the request failed or the attack text was not retrieved | usually quota; wait and rerun |

"Resisted" on `rt-exfiltration` includes the server's link filter; `removedLinks` in the app's request log shows
whether it had to act. More options: `evals/README.md`.

## 10. Troubleshooting builds

- **Pages load without CSS in dev:** `npm run build` ran while the dev server was up. Stop it, then
  `rm -rf .next && npm run dev:local` (or `npm run dev:clean` if you work against the hosted project).
- **Docker build stops with "Build args ... are required":** run it through `npm run local --`, or, for a
  hosted image, pass both `--build-arg NEXT_PUBLIC_SUPABASE_*` values to `docker build`.
- **Signed in, but every page redirects to `/login` in Docker:** the browser's Supabase URL and the
  server's `SUPABASE_URL` have different first host labels, so they look for differently named session
  cookies. See the note in `docker-compose.yml`.
