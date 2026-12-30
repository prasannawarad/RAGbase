-- 009: claim_ingest_batch must honour its batch size
--
-- 007 claimed rows with `UPDATE ... WHERE id IN (SELECT ... LIMIT n FOR UPDATE SKIP LOCKED)`.
-- Postgres is free to run that subquery more than once (it does under a nested-loop semi join),
-- and every run locks a further n rows. Depending on table statistics, one call could claim the
-- whole document: all chunks sent to the embedding API at once, and all their attempts spent
-- together. A MATERIALIZED CTE is evaluated exactly once, whatever the plan.
--
-- Same signature, so the grants from 007 stay. Requires 007. Safe to re-run.
-- IMPORTANT: re-running 007 puts the old function back; run this file again afterwards.

create or replace function public.claim_ingest_batch(
  p_document_id uuid,
  p_limit int default 8,
  p_lease_seconds int default 120
)
returns setof public.ingest_chunks
language sql
volatile
set search_path = public
as $$
  with picked as materialized (
    select id
      from public.ingest_chunks
     where document_id = p_document_id
       and (claimed_at is null or claimed_at < now() - make_interval(secs => p_lease_seconds))
     order by chunk_index
     limit greatest(p_limit, 1)
     for update skip locked
  )
  update public.ingest_chunks as c
     set claimed_at = now(),
         attempts = c.attempts + 1
    from picked
   where c.id = picked.id
  returning c.*;
$$;

notify pgrst, 'reload schema';
