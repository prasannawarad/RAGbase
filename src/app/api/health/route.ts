import { NextResponse } from "next/server";
import { apiError, withRoute } from "@/lib/api/http";
import { guardRequest } from "@/lib/apiGuard";
import { logger } from "@/lib/logger";
import { isTracingEnabled } from "@/lib/observability";
import { getSupabaseAnonKey, getSupabaseProjectUrl } from "@/lib/supabase/env";

/**
 * GET /api/health          liveness: the process is serving. Touches nothing.
 * GET /api/health?deep=1   readiness: also proves the database answers. 503 if it doesn't.
 *
 * Unauthenticated, so it reports only ok / configured / not_configured: no URLs, versions,
 * model names or error text.
 */

export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const DB_TIMEOUT_MS = 2000;
const NO_STORE = { "Cache-Control": "no-store" };

async function checkDatabase(): Promise<"ok" | "unreachable" | "not_configured"> {
  const url = getSupabaseProjectUrl();
  const anon = getSupabaseAnonKey();
  if (!url || !anon) return "not_configured";
  try {
    // A real table, so the request reaches Postgres. The anon role has no access to it, so the
    // healthy answer is a "permission denied" SQLSTATE, which only Postgres can produce.
    const res = await fetch(`${url}/rest/v1/documents?select=id&limit=1`, {
      headers: { apikey: anon },
      cache: "no-store",
      signal: AbortSignal.timeout(DB_TIMEOUT_MS),
    });
    const json: unknown = await res.json().catch(() => null);
    // PostgREST answers a select with an array; any other 200 is something else listening there.
    if (res.ok && Array.isArray(json)) return "ok";
    const body = json as { code?: unknown } | null;
    if (res.status < 500 && typeof body?.code === "string" && /^[0-9A-Z]{5}$/.test(body.code)) return "ok";
    logger.warn("health: database check failed", { status: res.status, dbCode: body?.code });
  } catch (e) {
    logger.warn("health: database unreachable", { err: e });
  }
  return "unreachable";
}

const configured = (...values: (string | undefined)[]) =>
  values.some((v) => v?.trim()) ? "configured" : "not_configured";

async function health(req: Request): Promise<Response> {
  if (new URL(req.url).searchParams.get("deep") !== "1") {
    return NextResponse.json({ status: "ok" }, { headers: NO_STORE });
  }

  const blocked = await guardRequest(req, { name: "health-deep", limit: 10 });
  if (blocked) return blocked;

  const { env } = process;
  const checks = {
    database: await checkDatabase(),
    redis: configured(env.UPSTASH_REDIS_REST_URL && env.UPSTASH_REDIS_REST_TOKEN),
    llm: configured(env.GROQ_API_KEY, env.GEMINI_API_KEY),
    tracing: isTracingEnabled() ? "configured" : "not_configured",
    errorReporting: configured(env.SENTRY_DSN),
  };
  if (checks.database !== "ok") {
    const res = apiError(503, "unavailable", "Database unavailable", { status: "unavailable", checks });
    res.headers.set("Cache-Control", "no-store");
    return res;
  }
  return NextResponse.json({ status: "ok", checks }, { headers: NO_STORE });
}

export const GET = withRoute("/api/health", health, { quiet: true });
