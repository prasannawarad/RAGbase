import { AUTH_TIMEOUT_MS } from "@/lib/security/authTimeout";

/**
 * Tells "the auth server refused this session" from "the auth server is having a bad day".
 *
 * Supabase's client deletes the stored session after any refresh error it does not consider retryable, and
 * that includes 429 and 540 (paused project). One rate-limited minute would sign users out, and a guest who
 * is signed out loses their documents for good. So only a real refusal may end a session.
 *
 * Used by the browser client too: no server-only imports.
 */
const REFUSED_STATUSES = new Set([400, 401, 403]);

/** `error` is what auth.getUser() returned. No status means the reply was unreadable: not a refusal. */
export function isRefusal(error: { status?: number }): boolean {
  return error.status !== undefined && REFUSED_STATUSES.has(error.status);
}

const urlOf = (input: RequestInfo | URL) =>
  typeof input === "string" ? input : input instanceof URL ? input.href : input.url;
const isRefreshCall = (input: RequestInfo | URL) => urlOf(input).includes("/token?grant_type=refresh_token");

/** An HTML 403 comes from a proxy or firewall, not from the auth server. */
function refreshWasAnswered(res: Response): boolean {
  if (res.ok) return true;
  return REFUSED_STATUSES.has(res.status) && (res.headers.get("content-type") ?? "").includes("json");
}

/**
 * For server clients. Pass `fetch` to the client, and skip cookie writes while `failed()` is true: the only
 * write the library makes after a failed refresh is the deletion we do not want.
 */
export function trackRefresh() {
  let failed = false;
  return {
    failed: () => failed,
    fetch: async (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
      if (!isRefreshCall(input)) return fetch(input, init);
      failed = true;
      const res = await fetch(input, init);
      failed = !refreshWasAnswered(res);
      return res;
    },
  };
}

/**
 * Limit for the browser's other auth calls (sign in, sign up, new guest). Generous, because giving up on a
 * new guest that the server did create leaves an empty account behind.
 */
const SIGN_IN_TIMEOUT_MS = 30_000;

/**
 * For the browser client, which writes its own cookies: report those failures as a 503, which it retries.
 * Session checks are aborted when they time out, because Chrome queues an identical GET behind one that is
 * still pending: without the abort, "try again" stays stuck after the server has recovered.
 */
export async function browserAuthFetch(input: RequestInfo | URL, init?: RequestInit): Promise<Response> {
  const isUserCheck = urlOf(input).endsWith("/auth/v1/user") && (init?.method ?? "GET") === "GET";
  const limit = isUserCheck || isRefreshCall(input) ? AUTH_TIMEOUT_MS : SIGN_IN_TIMEOUT_MS;
  const res = await fetch(input, { ...init, signal: AbortSignal.timeout(limit) });
  return isRefreshCall(input) && !refreshWasAnswered(res) ? new Response(null, { status: 503 }) : res;
}
