/**
 * Run `open` with a signal that follows `signal` only until the response is open. From then on the stream's
 * own cancel() ends it, so a departed client is logged once, as "aborted", and not as a provider error.
 */
export async function abortWhileOpening<T>(signal: AbortSignal | undefined, open: (signal: AbortSignal) => Promise<T>): Promise<T> {
  const opening = new AbortController();
  const abort = () => opening.abort(signal?.reason);
  if (signal?.aborted) abort();
  else signal?.addEventListener("abort", abort, { once: true });
  try {
    return await open(opening.signal);
  } finally {
    signal?.removeEventListener("abort", abort);
  }
}
