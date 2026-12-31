import { NextResponse } from "next/server";
import type { ZodType, ZodTypeDef } from "zod";
import { LIMITS } from "@/lib/api/schemas";
import { reportError } from "@/lib/errorReporting";
import { logCompletion, logger, resolveRequestId, runWithRequestContext, type RequestContext } from "@/lib/logger";

/**
 * Shared HTTP helpers for API routes.
 *
 * Error contract (every non-2xx JSON response):
 *   { error: string, code: string, ...extra }
 * `error` stays a human-readable string so existing clients (`data.error`) keep working;
 * `code` is a stable machine-readable value clients and tests can branch on.
 */

export type ApiErrorCode =
  | "bad_request"
  | "validation_failed"
  | "payload_too_large"
  | "unauthorized"
  | "forbidden"
  | "not_found"
  | "rate_limited"
  | "not_configured"
  | "internal_error"
  | "unavailable";

export function apiError(
  status: number,
  code: ApiErrorCode,
  message: string,
  extra?: Record<string, unknown>
): NextResponse {
  return NextResponse.json({ error: message, code, ...extra }, { status });
}

/** Diagnostic detail is only safe to show outside production. */
export function devDetails(details: unknown): Record<string, unknown> {
  return process.env.NODE_ENV === "production" || details == null ? {} : { details };
}

export type ParseResult<T> = { ok: true; data: T } | { ok: false; response: NextResponse };

/**
 * Read, size-cap, JSON-parse and schema-validate a request body in one step.
 * Never trusts Content-Length alone: the body text length is checked after reading.
 */
export async function parseBody<T>(
  req: Request,
  schema: ZodType<T, ZodTypeDef, unknown>,
  maxBytes: number = LIMITS.bodyBytesDefault
): Promise<ParseResult<T>> {
  const declared = Number(req.headers.get("content-length"));
  if (Number.isFinite(declared) && declared > maxBytes) {
    return { ok: false, response: apiError(413, "payload_too_large", "Request body too large") };
  }

  let text: string;
  try {
    text = await req.text();
  } catch {
    return { ok: false, response: apiError(400, "bad_request", "Could not read request body") };
  }
  if (text.length > maxBytes) {
    return { ok: false, response: apiError(413, "payload_too_large", "Request body too large") };
  }

  let json: unknown;
  try {
    json = JSON.parse(text);
  } catch {
    return { ok: false, response: apiError(400, "bad_request", "Invalid JSON body") };
  }

  return validate(schema, json);
}

/** Enough to fix a request by; without a cap the reply grows with the number of mistakes in the body. */
const MAX_ISSUES = 10;
/** Zod quotes the rejected value in some messages (enums), so a long one would be echoed back. */
const MAX_MESSAGE_CHARS = 200;

/** Validate an already-parsed value (e.g. route params). */
export function validate<T>(schema: ZodType<T, ZodTypeDef, unknown>, value: unknown): ParseResult<T> {
  const parsed = schema.safeParse(value);
  if (parsed.success) return { ok: true, data: parsed.data };
  const issues = parsed.error.issues.slice(0, MAX_ISSUES).map((i) => ({
    path: i.path.join("."),
    message: i.message.slice(0, MAX_MESSAGE_CHARS),
  }));
  const first = issues[0];
  const message = first?.path ? `Invalid "${first.path}": ${first.message}` : "Invalid request";
  return { ok: false, response: apiError(400, "validation_failed", message, { issues }) };
}

/**
 * Wrap a route handler with request-scoped logging: a request id (accepted or generated, echoed
 * as `x-request-id`, attached to every log line), one "request completed" line with route,
 * status, duration and user id, and a last-resort catch that keeps the `{ error, code }` contract.
 * Streaming handlers call `deferCompletion()` so the line is written when the stream ends.
 */
export function withRoute<A extends unknown[]>(
  route: string,
  handler: (req: Request, ...args: A) => Promise<Response>,
  options: { quiet?: boolean } = {}
): (req: Request, ...args: A) => Promise<Response> {
  return (req, ...args) => {
    const ctx: RequestContext = {
      requestId: resolveRequestId(req.headers.get("x-request-id")),
      route,
      method: req.method,
    };
    return runWithRequestContext(ctx, async () => {
      let res: Response;
      try {
        res = await handler(req, ...args);
      } catch (e) {
        ctx.deferred = false;
        void reportError("unhandled route error", e);
        res = apiError(500, "internal_error", "Internal server error");
      }
      try {
        res.headers.set("x-request-id", ctx.requestId);
      } catch {
        // Response.redirect() and fetch() responses have immutable headers: copy them.
        res = new Response(res.body, res);
        res.headers.set("x-request-id", ctx.requestId);
      }
      if (!ctx.deferred) {
        // Quiet routes (liveness probes) only log at info level and above when something is wrong.
        if (options.quiet && res.status < 400) logger.debug("request completed", { status: res.status });
        else logCompletion(res.status);
      }
      return res;
    });
  };
}
