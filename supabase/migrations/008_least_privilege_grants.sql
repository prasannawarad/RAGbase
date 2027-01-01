-- 008: Trim table privileges of the API roles
--
-- Supabase grants ALL on new public tables to anon/authenticated by default. 005 and 007 meant
-- authenticated to have select/insert/update/delete only, but GRANT adds to the defaults rather
-- than replacing them, so TRUNCATE (which ignores Row Level Security), REFERENCES and TRIGGER
-- stayed, and on Postgres 17 MAINTAIN too (which allows LOCK TABLE ... ACCESS EXCLUSIVE). PostgREST
-- exposes none of them, so this was not reachable through the API; they are removed so the database
-- matches the intent even for a direct SQL connection.
--
-- Requires 007. Safe to re-run.

revoke truncate, references, trigger
  on public.documents, public.chunks, public.ingest_chunks
  from anon, authenticated;

-- MAINTAIN only exists from Postgres 17; naming it on an older server is a syntax error.
do $$
begin
  if current_setting('server_version_num')::int >= 170000 then
    execute 'revoke maintain on public.documents, public.chunks, public.ingest_chunks from anon, authenticated';
  end if;
end $$;
