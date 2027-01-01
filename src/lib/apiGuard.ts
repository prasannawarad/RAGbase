import "server-only";
import type { NextResponse } from "next/server";
import { apiError } from "@/lib/api/http";
import { __resetRateLimitForTests, rateLimit } from "@/lib/rateLimit";

/**
 * Abuse guard for the API routes, in two stages around authentication:
 *
 *  guardRequest (before auth)
 *    1. Same-origin check — rejects browser requests coming from a page NOT served by this
 *       deployment (Origin/Referer allowlist), so another site can't drive your endpoints.
 *    2. Per-IP rate limit.
 *  guardUser / guardDailyBudget (after auth)
 *    3. Per-user rate limit and daily budget, so rotating IPs doesn't evade the limits.
 *
 * Limiter backend (src/lib/rateLimit.ts): Upstash Redis sliding window when
 * UPSTASH_REDIS_REST_URL/TOKEN are set (shared across all serverless instances — a real limit);
 * otherwise an in-memory window that is per warm instance and resets on cold start.
 *
 * LIMITATIONS (be honest in an interview):
 *  - Without Redis configured the limit is only best-effort per instance.
 *  - The origin check only constrains browsers (curl/servers send no Origin). That's
 *    fine: cross-site browser abuse is what it targets; floods are the rate limiter's job.
 *
 * Allowed origins (scheme + host + port must all match):
 *  - localhost / 127.0.0.1 on any port when NODE_ENV !== "production"
 *  - the deployment's own host over https (Vercel `VERCEL_URL`, `VERCEL_BRANCH_URL`, `VERCEL_PROJECT_PRODUCTION_URL`)
 *  - the optional `ALLOWED_ORIGINS` env (comma-separated, e.g. "https://ragbase.example.com"; an entry
 *    without a scheme means https)
 *
 * ALLOWED_ORIGINS lists other addresses THIS app is served from, such as a custom domain. It does not
 * turn on CORS: no route sends Access-Control-* headers, so a page on another origin fails its preflight
 * and cannot read a response. The app has no cross-origin client, and the session cookie is SameSite=Lax.
 */

/** The origin of a URL, or null if unparseable. For configuration and Referer, never for an Origin header. */
function originOf(value: string): string | null {
  try {
    return new URL(value).origin;
  } catch {
    return null;
  }
}

function allowedOrigins(): Set<string> {
  const entries = [
    process.env.VERCEL_URL,
    process.env.VERCEL_BRANCH_URL,
    process.env.VERCEL_PROJECT_PRODUCTION_URL,
    ...(process.env.ALLOWED_ORIGINS ?? "").split(","),
  ];
  const origins = new Set<string>();
  for (const raw of entries) {
    const entry = raw?.trim();
    if (!entry) continue;
    const origin = originOf(entry.includes("://") ? entry : `https://${entry}`);
    // Non-web schemes all serialize to the opaque origin "null"; allowing that would match sandboxed pages.
    if (origin && origin !== "null") origins.add(origin);
  }
  return origins;
}

function isLocalDev(origin: string): boolean {
  return process.env.NODE_ENV !== "production" && /^https?:\/\/(localhost|127\.0\.0\.1)(:\d+)?$/.test(origin);
}

/**
 * The calling page's origin exactly as the browser serialized it. An Origin header is compared as text:
 * parsing would also accept `https://evil@app.example` or `blob:https://app.example/x`. A Referer is a full
 * URL, so it counts only if it literally starts with its own origin.
 */
function sourceOrigin(req: Request): string | null {
  const origin = req.headers.get("origin");
  if (origin) return origin;
  const referer = req.headers.get("referer");
  if (!referer) return null;
  const parsed = originOf(referer);
  return parsed && (referer === parsed || referer.startsWith(`${parsed}/`)) ? parsed : "invalid";
}

/**
 * Returns a 403 response if the request comes from a browser page on an origin that is
 * not in the allowlist. Requests with no Origin AND no Referer (curl, server-to-server)
 * are allowed through here — the rate limiter is their backstop.
 */
export function checkOrigin(req: Request): NextResponse | null {
  const origin = sourceOrigin(req);
  if (!origin) return null; // non-browser client; let the rate limiter handle it
  if (isLocalDev(origin) || allowedOrigins().has(origin)) return null;

  return apiError(403, "forbidden", "Forbidden: cross-origin request");
}

// --- Rate limiting is delegated to src/lib/rateLimit.ts (Redis when configured, else memory) ---

function clientIp(req: Request): string {
  const fwd = req.headers.get("x-forwarded-for");
  if (fwd) return fwd.split(",")[0]!.trim();
  return req.headers.get("x-real-ip")?.trim() || "unknown";
}

export type GuardOptions = {
  /** Max requests per IP per window. Default 30. */
  limit?: number;
  /** Window length in ms. Default 60_000 (1 minute). */
  windowMs?: number;
  /** Stable name for this route, so limits are tracked per-route. */
  name: string;
};

/**
 * Layer 1 (before authentication): same-origin check + per-IP rate limit. Returns a blocking
 * NextResponse (403 or 429) to return from the route handler, or null when the request may proceed.
 *
 *   const blocked = await guardRequest(req, { name: "chat", limit: 20 });
 *   if (blocked) return blocked;
 */
export async function guardRequest(req: Request, opts: GuardOptions): Promise<NextResponse | null> {
  const origin = checkOrigin(req);
  if (origin) return origin;

  const { ok, retryAfter } = await rateLimit(
    `ip:${opts.name}:${clientIp(req)}`,
    opts.limit ?? 30,
    opts.windowMs ?? 60_000
  );
  return ok ? null : tooMany(retryAfter);
}

/**
 * Layer 2 (after authentication): per-USER limit. The IP limit alone is not enough — one user can
 * rotate IPs, and one IP (an office, a university) can hold many legitimate users.
 */
export async function guardUser(userId: string, opts: GuardOptions): Promise<NextResponse | null> {
  const { ok, retryAfter } = await rateLimit(
    `user:${opts.name}:${userId}`,
    opts.limit ?? 30,
    opts.windowMs ?? 60_000
  );
  return ok ? null : tooMany(retryAfter);
}

const DAY_MS = 24 * 3600 * 1000;

/** Per-user daily budget for an expensive action (protects shared free-tier LLM quota). */
export async function guardDailyBudget(userId: string, name: string, perDay: number): Promise<NextResponse | null> {
  const { ok, retryAfter } = await rateLimit(`user:${name}-daily:${userId}`, perDay, DAY_MS);
  return ok ? null : tooMany(retryAfter, "Daily limit reached. Please try again later.");
}

/**
 * Per-user daily LLM budgets, DAILY_CHAT_LIMIT each: one for answers (chat, summary, agent) and one for the
 * optional search steps (rewrite, rerank). Apart, because a shared one let a search use up the answer it was for.
 */
export function guardLlmBudget(userId: string, use: "answer" | "search"): Promise<NextResponse | null> {
  const limit = Number(process.env.DAILY_CHAT_LIMIT);
  return guardDailyBudget(userId, use === "answer" ? "chat" : "search-llm", Number.isFinite(limit) && limit > 0 ? limit : 300);
}

function tooMany(retryAfter: number, message = "Too many requests. Please slow down."): NextResponse {
  const res = apiError(429, "rate_limited", message, { retryAfter });
  res.headers.set("Retry-After", String(retryAfter));
  return res;
}

/** Test hook: clears all rate-limit state. */
export function __resetGuardForTests(): void {
  __resetRateLimitForTests();
}
