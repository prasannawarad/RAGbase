-- Tenant-isolation, privilege and search checks for migrations 005/006/008.
-- Run with `npm run db:test`. Every check is an assertion: the script stops at the first failure.
-- Everything happens in one transaction that is rolled back, so it leaves no data behind.
\set ON_ERROR_STOP on
\set QUIET on
\pset pager off
begin;
-- Exact scans: other tenants' rows already in the database must not make the HNSW index
-- (which filters by tenant after the fact) return fewer rows than these assertions expect.
set local enable_indexscan = off;

insert into auth.users (id, email) values
 ('aaaaaaaa-0000-4000-8000-00000000a11c','rls-alice@test.invalid'),
 ('bbbbbbbb-0000-4000-8000-0000000000b0','rls-bob@test.invalid');

-- helper: deterministic pseudo-random vector
create function pg_temp.rv(seed int) returns vector language sql as $$
  select (select array_agg(sin(seed * g + g * 0.37))::vector(768) from generate_series(1,768) g)
$$;

-- Alice ingests a document with three chunks
set local role authenticated;
set local request.jwt.claim.sub = 'aaaaaaaa-0000-4000-8000-00000000a11c';
insert into documents (id, user_id, name, chunk_count) values ('d1000000-0000-4000-8000-000000000001', auth.uid(), 'alice-ops.md', 3);
insert into chunks (user_id, document_id, chunk_index, content, embedding) values
 (auth.uid(), 'd1000000-0000-4000-8000-000000000001', 0, 'Database backups run nightly at 02:00 UTC and are retained for 30 days.', pg_temp.rv(1)),
 (auth.uid(), 'd1000000-0000-4000-8000-000000000001', 1, 'Rate limiting is applied per user with a sliding window.',               pg_temp.rv(2)),
 (auth.uid(), 'd1000000-0000-4000-8000-000000000001', 2, 'The weather in the office is usually sunny.',                          pg_temp.rv(3));

-- Bob ingests his own
set local request.jwt.claim.sub = 'bbbbbbbb-0000-4000-8000-0000000000b0';
insert into documents (id, user_id, name, chunk_count) values ('d2000000-0000-4000-8000-000000000002', auth.uid(), 'bob-secret.md', 1);
insert into chunks (user_id, document_id, chunk_index, content, embedding) values
 (auth.uid(), 'd2000000-0000-4000-8000-000000000002', 0, 'Bob confidential: the backup password is hunter2.', pg_temp.rv(1));

do $$ begin
  assert (select array_agg(name) from documents) = array['bob-secret.md'], 'T1: Bob must see only his own documents';
  assert (select count(*) from chunks) = 1, 'T1: Bob must see only his own chunks';
end $$;

do $$ begin
  begin
    insert into chunks (user_id, document_id, chunk_index, content, embedding)
      values (auth.uid(), 'd1000000-0000-4000-8000-000000000001', 9, 'injected', pg_temp.rv(5));
  exception when insufficient_privilege then return;
  end;
  raise exception 'T2: Bob planted a chunk inside Alice''s document';
end $$;

do $$ begin
  begin
    insert into chunks (user_id, document_id, chunk_index, content, embedding)
      values ('aaaaaaaa-0000-4000-8000-00000000a11c', 'd2000000-0000-4000-8000-000000000002', 5, 'gift', pg_temp.rv(5));
  exception when insufficient_privilege then return;
  end;
  raise exception 'T2: Bob stored a chunk owned by Alice in his own document (it would appear in her search)';
end $$;

do $$ begin
  begin
    update chunks set user_id = 'aaaaaaaa-0000-4000-8000-00000000a11c';
  exception when insufficient_privilege then return;
  end;
  raise exception 'T2: Bob handed his chunk to Alice';
end $$;

do $$ begin
  begin
    insert into documents (user_id, name) values ('aaaaaaaa-0000-4000-8000-00000000a11c', 'forged');
  exception when insufficient_privilege then return;
  end;
  raise exception 'T3: Bob created a document owned by Alice';
end $$;

do $$
declare n int;
begin
  update documents set name = 'pwned' where id = 'd1000000-0000-4000-8000-000000000001';
  get diagnostics n = row_count;
  assert n = 0, 'T4: Bob updated Alice''s document';
  delete from documents where id = 'd1000000-0000-4000-8000-000000000001';
  get diagnostics n = row_count;
  assert n = 0, 'T4: Bob deleted Alice''s document';
end $$;

-- Unqualified UPDATE / DELETE need no SELECT access, so only the UPDATE / DELETE policies stand in the
-- way: Bob must touch exactly his own single row. The inner exception undoes both statements.
do $$
declare t text; col text; updated int; deleted int;
begin
  foreach t in array array['chunks', 'documents'] loop
    col := case t when 'chunks' then 'content' else 'name' end;
    begin
      execute format('update %I set %I = %L', t, col, 'pwned');
      get diagnostics updated = row_count;
      execute format('delete from %I', t);
      get diagnostics deleted = row_count;
      raise exception using errcode = 'P9999';
    exception when sqlstate 'P9999' then null;
    end;
    assert updated = 1, format('T4: Bob updated %s rows of %s, only 1 is his', updated, t);
    assert deleted = 1, format('T4: Bob deleted %s rows of %s, only 1 is his', deleted, t);
  end loop;
end $$;

do $$ begin
  assert (select array_agg(distinct document_id) from hybrid_search_chunks('backup password', pg_temp.rv(1), 5, null))
       = array['d2000000-0000-4000-8000-000000000002'::uuid], 'T5: Bob''s hybrid search leaked another tenant';
  assert (select count(*) from match_chunks(pg_temp.rv(1), 5, null)) = 1, 'T6: Bob''s vector search leaked another tenant';
  assert (select count(*) from match_chunks(pg_temp.rv(1), 5, 'd1000000-0000-4000-8000-000000000001')) = 0,
         'T6: filtering on Alice''s document id returned her chunks to Bob';
end $$;

set local request.jwt.claim.sub = 'aaaaaaaa-0000-4000-8000-00000000a11c';
do $$ begin
  -- the query vector points at the weather chunk, so only the keyword leg can rank backups first
  assert (select content from hybrid_search_chunks('When do backups run nightly?', pg_temp.rv(3), 3, null) limit 1)
         like 'Database backups%', 'T7: hybrid search did not rank the keyword match first';
  assert (select count(*) from match_chunks(pg_temp.rv(2), 2, 'd1000000-0000-4000-8000-000000000001')) = 2,
         'T8: filtered vector search with topK=2 must return 2 rows';
  assert (select count(*) from hybrid_search_chunks('the and of', pg_temp.rv(1), 3, null)) = 3,
         'T9: a stopword-only query must still return the vector leg';
end $$;

-- anon: no table or function access at all
set local role anon;
do $$ begin
  begin perform count(*) from documents; raise exception 'T10: anon can read documents';
  exception when insufficient_privilege then null; end;
  begin perform count(*) from chunks; raise exception 'T10: anon can read chunks';
  exception when insufficient_privilege then null; end;
  begin perform count(*) from match_chunks(null::vector, 1, null); raise exception 'T10: anon can call match_chunks';
  exception when insufficient_privilege then null; end;
  begin perform count(*) from hybrid_search_chunks('x', null::vector, 1, null); raise exception 'T10: anon can call hybrid_search_chunks';
  exception when insufficient_privilege then null; end;
end $$;

-- an authenticated role with no user in the JWT sees nothing
set local role authenticated;
set local request.jwt.claim.sub = '';
do $$ begin
  assert (select count(*) from documents) = 0, 'T11: a session without a user can read documents';
end $$;

reset role;
do $$
declare
  t text; p text; f record; n int := 0;
  extra text[] := array['truncate', 'references', 'trigger'];
begin
  -- MAINTAIN (LOCK TABLE, VACUUM, ...) exists from Postgres 17
  if current_setting('server_version_num')::int >= 170000 then extra := extra || 'maintain'::text; end if;

  foreach t in array array['documents', 'chunks', 'ingest_chunks'] loop
    assert (select relrowsecurity from pg_class where oid = ('public.' || t)::regclass), 'T12: RLS disabled on ' || t;
    foreach p in array array['select', 'insert', 'update', 'delete'] || extra loop
      assert not has_table_privilege('anon', 'public.' || t, p), format('T12: anon has %s on %s', p, t);
    end loop;
    foreach p in array extra loop
      assert not has_table_privilege('authenticated', 'public.' || t, p), format('T12: authenticated has %s on %s', p, t);
    end loop;
  end loop;

  -- the three API functions run as the caller (so RLS applies) and are closed to anon
  for f in
    select oid, proname, prosecdef from pg_proc
     where pronamespace = 'public'::regnamespace
       and proname in ('match_chunks', 'hybrid_search_chunks', 'claim_ingest_batch')
  loop
    n := n + 1;
    assert not f.prosecdef, format('T13: %s is SECURITY DEFINER and would bypass RLS', f.proname);
    assert not has_function_privilege('anon', f.oid, 'execute'), format('T13: anon can execute %s', f.proname);
  end loop;
  assert n = 3, format('T13: expected 3 API functions (one signature each), found %s', n);
end $$;

rollback;
\echo 'rls_isolation: all checks passed'
