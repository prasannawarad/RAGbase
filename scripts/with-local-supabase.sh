#!/usr/bin/env bash
# Runs a command against the local Supabase stack by setting its URL and keys in the process
# environment, which takes precedence over .env.local in Next.js and in the CLI scripts.
# .env.local is neither read here nor modified; keys it defines that are not overridden below
# (GEMINI_API_KEY, GROQ_API_KEY, ...) still apply.
#
#   npm run local -- npm run eval:seed
#   npm run dev:local                     (same as: npm run local -- next dev)
set -euo pipefail
cd "$(dirname "$0")/.."

[[ $# -gt 0 ]] || { echo "usage: npm run local -- <command> [args...]" >&2; exit 2; }

status="$(npm run --silent supabase -- status -o env 2>/dev/null)" || {
  echo "Local Supabase is not running. Start it with: npm run db:start" >&2
  exit 1
}
value() { sed -n "s/^$1=\"\(.*\)\"$/\1/p" <<<"$status"; }
url="$(value API_URL)"
anon="$(value ANON_KEY)"
service="$(value SERVICE_ROLE_KEY)"
[[ -n "$url" && -n "$anon" && -n "$service" ]] || {
  echo "Could not read the URL and keys from 'supabase status'." >&2
  exit 1
}

export SUPABASE_URL="$url"
export NEXT_PUBLIC_SUPABASE_URL="$url"
export NEXT_PUBLIC_SUPABASE_ANON_KEY="$anon"
export SUPABASE_SERVICE_ROLE_KEY="$service"
# docker-compose.yml builds from this name only, so no env file can supply a hosted key by accident.
export LOCAL_SUPABASE_ANON_KEY="$anon"
# Keep local runs out of a shared Upstash database (rate limits and caches).
export UPSTASH_REDIS_REST_URL=""
export UPSTASH_REDIS_REST_TOKEN=""

exec "$@"
