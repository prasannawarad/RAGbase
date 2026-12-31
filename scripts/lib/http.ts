const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

export type Patience = { attempts?: number; maxWaitSeconds?: number; wait?: (ms: number) => Promise<void> };

/**
 * fetch against our own API, waiting as long as a 429 asks (`Retry-After`, or `retryAfter` in the body).
 * A wait over `maxWaitSeconds` is the daily budget, not the per-minute limit, so that 429 is returned.
 * `startedAt` is when the last attempt began, so waiting is not counted as latency.
 */
export async function fetchPatiently(url: string, init: RequestInit = {}, options: Patience = {}): Promise<{ res: Response; startedAt: number }> {
  const { attempts = 10, maxWaitSeconds = 120, wait = sleep } = options;
  for (let attempt = 1; ; attempt++) {
    const startedAt = Date.now();
    const res = await fetch(url, init);
    if (res.status !== 429 || attempt >= attempts) return { res, startedAt };
    const body = (await res.clone().json().catch(() => null)) as { retryAfter?: unknown } | null;
    const seconds = Number(res.headers.get("retry-after")) || Number(body?.retryAfter) || 5;
    if (seconds > maxWaitSeconds) return { res, startedAt };
    await wait(seconds * 1000);
  }
}
