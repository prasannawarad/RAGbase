import { after } from "next/server";
import { currentRequestContext, logger, scrubString, serializeError } from "@/lib/logger";

/**
 * Error reporting: always logs; also sends to Sentry when SENTRY_DSN is set (no-op otherwise,
 * same philosophy as Langfuse). Server side only.
 *
 * No SDK. @sentry/nextjs wraps the build and ships client code; @sentry/node brings an
 * OpenTelemetry tree. We need one thing — "a server error happened, here is the stack" — which
 * is a single HTTP POST of Sentry's envelope format. It also means nothing leaves the process
 * that isn't built below: no request bodies, headers, breadcrumbs or user ids.
 */

const TIMEOUT_MS = 2000;

export function parseDsn(dsn: string): { url: string; key: string } | null {
  try {
    const u = new URL(dsn);
    const segments = u.pathname.split("/").filter(Boolean);
    const projectId = segments.pop();
    if (!u.username || !projectId || !/^https?:$/.test(u.protocol)) return null;
    const prefix = segments.length ? `/${segments.join("/")}` : "";
    return { url: `${u.protocol}//${u.host}${prefix}/api/${projectId}/envelope/`, key: u.username };
  } catch {
    return null;
  }
}

/** "at fn (file:line:col)" → Sentry frames, oldest first. */
function toFrames(stack: string | undefined) {
  return (stack ?? "")
    .split("\n")
    .flatMap((line) => {
      const m = line.match(/^at (?:(.+?) \()?(.+?):(\d+):(\d+)\)?$/);
      return m ? [{ function: m[1] ?? "<anonymous>", filename: m[2], lineno: Number(m[3]), colno: Number(m[4]) }] : [];
    })
    .reverse();
}

/**
 * Logs immediately; delivery happens in the background. Request code calls `void reportError(...)`
 * so a slow Sentry never delays a response. The returned promise never rejects.
 */
export function reportError(message: string, error: unknown, fields: Record<string, unknown> = {}): Promise<void> {
  logger.error(message, { ...fields, err: error });
  const sent = send(message, error, fields);
  try {
    after(sent); // keeps a serverless instance alive until the event is delivered
  } catch {
    // Outside a request (tests, instrumentation): the promise just runs.
  }
  return sent;
}

async function send(message: string, error: unknown, fields: Record<string, unknown>): Promise<void> {
  const dsn = process.env.SENTRY_DSN?.trim();
  if (!dsn) return;
  const target = parseDsn(dsn);
  if (!target) {
    logger.warn("SENTRY_DSN is set but not a valid DSN; error not reported");
    return;
  }

  try {
    const safe = serializeError(error);
    const ctx = currentRequestContext();
    const eventId = crypto.randomUUID().replace(/-/g, "");
    const tag = (v: unknown) => (typeof v === "string" ? scrubString(v, 200) : undefined);
    const event = {
      event_id: eventId,
      timestamp: Date.now() / 1000,
      platform: "node",
      level: "error",
      environment: process.env.VERCEL_ENV || process.env.NODE_ENV,
      release: process.env.VERCEL_GIT_COMMIT_SHA,
      message: { formatted: scrubString(message) },
      exception: { values: [{ type: safe.name, value: safe.message, stacktrace: { frames: toFrames(safe.stack) } }] },
      tags: {
        requestId: ctx?.requestId ?? tag(fields.requestId),
        route: ctx?.route ?? tag(fields.route),
        code: safe.code,
        provider: safe.provider,
        model: safe.model,
        status: safe.status,
      },
    };
    const envelope = [{ event_id: eventId, sent_at: new Date().toISOString() }, { type: "event" }, event]
      .map((part) => JSON.stringify(part))
      .join("\n");
    const res = await fetch(target.url, {
      method: "POST",
      headers: {
        "Content-Type": "application/x-sentry-envelope",
        "X-Sentry-Auth": `Sentry sentry_version=7, sentry_key=${target.key}, sentry_client=ragbase/1`,
      },
      body: envelope,
      signal: AbortSignal.timeout(TIMEOUT_MS),
    });
    if (!res.ok) logger.warn("error report rejected", { status: res.status });
  } catch (e) {
    logger.warn("error report failed", { err: e });
  }
}
