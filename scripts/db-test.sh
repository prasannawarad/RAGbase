#!/usr/bin/env bash
# Runs the SQL assertion suites (supabase/tests/*.sql) against a database that already has the
# migrations applied:
#   - default: the local Supabase stack (npm run db:start), via psql inside its container
#   - DATABASE_URL=postgresql://... : any other LOCAL database, via your own psql (used by CI)
# Each suite runs in a transaction that is rolled back.
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ -n "${DATABASE_URL:-}" ]]; then
  # These suites create fake users; never point them at a hosted project.
  if [[ ! "$DATABASE_URL" =~ ^postgres(ql)?://([^/@]*@)?(localhost|127\.0\.0\.1)(:[0-9]+)?(/[^?]*)?$ ]]; then
    echo "db:test refuses a non-local DATABASE_URL" >&2
    exit 1
  fi
  run=(psql "$DATABASE_URL")
else
  run=(docker exec -i supabase_db_ragbase psql -U postgres -d postgres)
fi

for suite in supabase/tests/rls_isolation.sql supabase/tests/ingest_claim.sql; do
  "${run[@]}" -X -q -v ON_ERROR_STOP=1 -f - < "$suite"
done
