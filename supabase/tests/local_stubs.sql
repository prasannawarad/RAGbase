-- Minimal stand-ins for the parts of Supabase that the migrations and RLS tests depend on, so they
-- can run on a plain Postgres + pgvector (this is what CI does: .github/workflows/ci.yml).
-- NEVER run this against a Supabase database, local or hosted: it already has all of this.
--
--   createdb ragtest
--   psql ragtest -v ON_ERROR_STOP=1 -f supabase/tests/local_stubs.sql
--   for f in supabase/migrations/[0-9]*.sql; do psql ragtest -v ON_ERROR_STOP=1 -f "$f"; done
--   DATABASE_URL=postgresql://localhost/ragtest npm run db:test
--
-- Roles are cluster-wide, so they are only created if missing.
create extension if not exists vector;
do $$
begin
  if not exists (select 1 from pg_roles where rolname = 'anon') then create role anon nologin; end if;
  if not exists (select 1 from pg_roles where rolname = 'authenticated') then create role authenticated nologin; end if;
  if not exists (select 1 from pg_roles where rolname = 'service_role') then create role service_role nologin bypassrls; end if;
end $$;
create schema auth;
create table auth.users (id uuid primary key default gen_random_uuid(), email text);
create function auth.uid() returns uuid language sql stable as $$
  select nullif(current_setting('request.jwt.claim.sub', true), '')::uuid
$$;
grant usage on schema public, auth to anon, authenticated, service_role;
grant execute on function auth.uid() to anon, authenticated, service_role;
-- Supabase grants new public tables/functions to all API roles by default; mirror that so the
-- revokes in migrations 005-008 are actually exercised.
alter default privileges in schema public grant all on tables to anon, authenticated, service_role;
alter default privileges in schema public grant execute on functions to anon, authenticated, service_role;
