-- Checks for migration 007 (background ingestion). Run with `npm run db:test`.
-- Every check is an assertion; the whole script is one transaction that is rolled back.
-- Not covered here: two CONCURRENT claimers (needs two sessions); SKIP LOCKED handles that.
\set ON_ERROR_STOP on
\set QUIET on
\pset pager off
begin;
insert into auth.users (id, email) values
 ('aaaaaaaa-1111-4000-8000-00000000a11c','ing-alice@test.invalid'),
 ('bbbbbbbb-1111-4000-8000-0000000000b0','ing-bob@test.invalid');

-- Alice queues a 10-chunk document
set local role authenticated;
set local request.jwt.claim.sub = 'aaaaaaaa-1111-4000-8000-00000000a11c';
insert into documents (id, user_id, name, chunk_count, status, content_hash)
 values ('d4000000-0000-4000-8000-00000000000a', auth.uid(), 'big.txt', 10, 'queued', 'hash-1');
insert into ingest_chunks (document_id, user_id, chunk_index, content)
 select 'd4000000-0000-4000-8000-00000000000a', auth.uid(), g, 'chunk ' || g from generate_series(0, 9) g;

-- Force the nested-loop plan under which 007's original claim query re-ran its LIMIT subquery and
-- claimed every row (fixed in 009). The planner picks it on its own for some table statistics.
set local enable_hashjoin = off;
set local enable_mergejoin = off;

do $$
declare doc constant uuid := 'd4000000-0000-4000-8000-00000000000a';
begin
  assert (select array_agg(chunk_index order by chunk_index) from claim_ingest_batch(doc, 4) where attempts = 1)
         = array[0,1,2,3], 'T1: first claim must return chunks 0-3 with attempts=1';
  assert (select array_agg(chunk_index order by chunk_index) from claim_ingest_batch(doc, 4)) = array[4,5,6,7],
         'T2: second claim must skip leased rows';
  assert (select array_agg(chunk_index order by chunk_index) from claim_ingest_batch(doc, 4)) = array[8,9],
         'T3: third claim must return the remainder';
  assert (select count(*) from claim_ingest_batch(doc, 4)) = 0, 'T4: claimed rows were handed out twice';

  -- a crashed worker: its lease expires
  update ingest_chunks set claimed_at = now() - interval '5 minutes' where document_id = doc and chunk_index < 4;
  assert (select array_agg(chunk_index order by chunk_index) from claim_ingest_batch(doc, 10) where attempts = 2)
         = array[0,1,2,3], 'T5: expired leases must be claimable again with attempts=2';
end $$;

do $$ begin
  begin
    insert into documents (user_id, name, chunk_count, status, content_hash)
      values (auth.uid(), 'dup.txt', 1, 'queued', 'hash-1');
  exception when unique_violation then return;
  end;
  raise exception 'T6: duplicate content hash accepted for the same user';
end $$;

insert into chunks (user_id, document_id, chunk_index, content, embedding)
 values (auth.uid(), 'd4000000-0000-4000-8000-00000000000a', 0, 'c0', (select array_agg(0.1)::vector(768) from generate_series(1,768)))
 on conflict (document_id, chunk_index) do nothing;
insert into chunks (user_id, document_id, chunk_index, content, embedding)
 values (auth.uid(), 'd4000000-0000-4000-8000-00000000000a', 0, 'c0-again', (select array_agg(0.1)::vector(768) from generate_series(1,768)))
 on conflict (document_id, chunk_index) do nothing;
do $$ begin
  assert (select array_agg(content) from chunks where document_id = 'd4000000-0000-4000-8000-00000000000a') = array['c0'],
         'T7: re-writing a chunk must not duplicate it';
end $$;

-- Bob cannot see, claim, or plant staging rows in Alice's document
set local request.jwt.claim.sub = 'bbbbbbbb-1111-4000-8000-0000000000b0';
do $$ begin
  assert (select count(*) from ingest_chunks) = 0, 'T8: Bob sees Alice''s staging rows';
  assert (select count(*) from claim_ingest_batch('d4000000-0000-4000-8000-00000000000a', 10)) = 0, 'T8: Bob claimed Alice''s rows';
  begin
    insert into ingest_chunks (document_id, user_id, chunk_index, content)
      values ('d4000000-0000-4000-8000-00000000000a', auth.uid(), 99, 'planted');
  exception when insufficient_privilege then return;
  end;
  raise exception 'T8: Bob planted a staging row in Alice''s document';
end $$;

set local role anon;
do $$ begin
  begin perform count(*) from ingest_chunks; raise exception 'T9: anon can read ingest_chunks';
  exception when insufficient_privilege then null; end;
  begin perform count(*) from claim_ingest_batch('d4000000-0000-4000-8000-00000000000a', 1); raise exception 'T9: anon can claim';
  exception when insufficient_privilege then null; end;
end $$;

set local role authenticated;
set local request.jwt.claim.sub = 'aaaaaaaa-1111-4000-8000-00000000a11c';
delete from documents where id = 'd4000000-0000-4000-8000-00000000000a';
reset role;
do $$ begin
  assert (select count(*) from ingest_chunks where document_id = 'd4000000-0000-4000-8000-00000000000a') = 0,
         'T10: deleting a document must cascade to its staging rows';
end $$;

rollback;
\echo 'ingest_claim: all checks passed'
