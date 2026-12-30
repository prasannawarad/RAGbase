-- 008: Trim table privileges of the API roles
--
-- Supabase grants ALL on new public tables to anon/authenticated by default. 005 and 007 meant
-- authenticated to have select/insert/update/delete only, but GRANT adds to the defaults rather
-- than replacing them, so TRUNCATE (which ignores Row Level Security), REFERENCES and TRIGGER
-- stayed. PostgREST exposes none of the three, so this was not reachable through the API; it is
-- removed so the database matches the intent even for a direct SQL connection.
--
-- Requires 007. Safe to re-run.

revoke truncate, references, trigger
  on public.documents, public.chunks, public.ingest_chunks
  from anon, authenticated;
