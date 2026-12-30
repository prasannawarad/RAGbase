/**
 * Upper bound on one session check (middleware, requireUser). auth.getUser() has no timeout of its own,
 * and its refresh retries can run for 30 s, so a hung auth server would otherwise hang every request.
 */
export const AUTH_TIMEOUT_MS = 3_000;

/**
 * Settles like `work`, or rejects after AUTH_TIMEOUT_MS. Callers must treat a rejection as "not verified",
 * never as signed in. `work` itself is not cancelled; its late result is ignored.
 */
export async function withAuthTimeout<T>(work: Promise<T>): Promise<T> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeout = new Promise<never>((_, reject) => {
    timer = setTimeout(() => reject(new Error(`Auth check exceeded ${AUTH_TIMEOUT_MS} ms`)), AUTH_TIMEOUT_MS);
  });
  try {
    return await Promise.race([work, timeout]);
  } finally {
    clearTimeout(timer);
  }
}
