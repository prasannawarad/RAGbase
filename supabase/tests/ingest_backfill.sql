-- Checks the chunks_done backfill of migration 007. Run with `npm run db:test`, which puts the migration's
-- own statement where the marker line is. One transaction, rolled back.
\set ON_ERROR_STOP on
\set QUIET on
\pset pager off
begin;
insert into auth.users (id, email) values ('cccccccc-2222-4000-8000-00000000000c','backfill@test.invalid');

-- id suffix, status, chunk_count, chunks_done before, rows actually in `chunks`
create temp table cases (n int, what text, status text, chunk_count int, done int, stored int, expected int) on commit drop;
insert into cases values
 (1, 'healthy document from before 007',        'indexed',    3, 0, 3, 3),
 (2, 'damaged: two of five chunks never saved', 'indexed',    5, 0, 3, 3),
 (3, 'damaged: no chunk saved at all',          'indexed',    4, 0, 0, 0),
 (4, 'still being ingested',                    'processing', 4, 0, 2, 0),
 (5, 'indexed with progress already recorded',  'indexed',    4, 2, 4, 2),
 (6, 'no chunks expected',                      'indexed',    0, 0, 0, 0);

create function pg_temp.doc(n int) returns uuid language sql as $$
  select ('d7000000-0000-4000-8000-' || lpad(n::text, 12, '0'))::uuid
$$;
insert into documents (id, user_id, name, status, chunk_count, chunks_done)
  select pg_temp.doc(n), 'cccccccc-2222-4000-8000-00000000000c', what, status, chunk_count, done from cases;
insert into chunks (user_id, document_id, chunk_index, content, embedding)
  select 'cccccccc-2222-4000-8000-00000000000c', pg_temp.doc(n), g, 'x',
         (select array_agg(0.1)::vector(768) from generate_series(1,768))
    from cases, generate_series(0, stored - 1) g;

-- @007-backfill

do $$
declare c record; actual int;
begin
  for c in select * from cases order by n loop
    select chunks_done into actual from documents where id = pg_temp.doc(c.n);
    assert actual = c.expected, format('B%s (%s): chunks_done is %s, expected %s', c.n, c.what, actual, c.expected);
  end loop;
end $$;

rollback;
\echo 'ingest_backfill: all checks passed'
