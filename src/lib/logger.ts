import { AsyncLocalStorage } from "node:async_hooks";

/**
 * Structured server logging: one JSON object per line in production, a readable line in dev.
 *
 * Privacy rule: document text, queries, prompts, emails, tokens and keys never reach a log.
 * Callers should not pass them; `redact()` is the safety net when they (or a provider error
 * message) do. Every field and message goes through it.
 *
 * No `server-only` import: scripts/*.ts load this through gemini.ts under plain Node.
 */

export type LogLevel = "debug" | "info" | "warn" | "error";
type Fields = Record<string, unknown>;

const ORDER: Record<LogLevel | "silent", number> = { debug: 10, info: 20, warn: 30, error: 40, silent: 100 };

// --- redaction -------------------------------------------------------------------

const REDACTED = "[redacted]";
const MAX_STRING = 500;
const MAX_ERROR_MESSAGE = 300;
const MAX_ITEMS = 20;
const MAX_DEPTH = 6;

/** Compared after lower-casing and stripping `_`/`-`. */
const SENSITIVE_KEYS = new Set([
  "text", "texts", "rawtext", "content", "contents", "chunk", "chunks", "snippet", "contentsnippet",
  "query", "queries", "searchquery", "rewrittenquery", "followupquery", "question",
  "prompt", "prompts", "answer", "history", "messages", "input", "output", "body",
  "results", "documents", "docs", "rows", "embedding", "embeddings", "vector",
  "documentname", "docname", "filename", "details", "hint", "failedgeneration",
  "auth", "key", "dsn", "headers", "message",
]);
/** Any word of a compound key (userQuery, chunk_text) that marks it as content. */
const SENSITIVE_WORDS = new Set([
  "text", "texts", "content", "contents", "query", "queries", "question", "prompt", "prompts",
  "payload", "snippet", "title", "name",
]);
const SENSITIVE_PARTS = ["password", "passwd", "secret", "token", "apikey", "anonkey", "authorization", "cookie", "email"];

const SECRET_ENV = [
  "GROQ_API_KEY", "GEMINI_API_KEY", "SUPABASE_SERVICE_ROLE_KEY", "LANGFUSE_SECRET_KEY",
  "UPSTASH_REDIS_REST_TOKEN", "EVAL_PASSWORD", "SENTRY_DSN",
];

const PATTERNS: [RegExp, string][] = [
  [/eyJ[\w-]+\.[\w-]+\.[\w-]*/g, REDACTED],
  [/\bBearer\s+[^\s"',]+/gi, `Bearer ${REDACTED}`],
  [/\b(?:gsk_|sk-|pk-lf-|sb_secret_|sb_publishable_|AIza)[\w-]{8,}/g, REDACTED],
  [/([?&#](?:key|token|code|sig|signature)=)[^&\s"']+/gi, `$1${REDACTED}`],
  [/\b((?:password|passwd|client_secret|token_hash|access_token|refresh_token|apikey|api_key|x-amz-signature)\s*[=:]\s*)[^&\s"',;]+/gi, `$1${REDACTED}`],
  [/\bBasic\s+[A-Za-z0-9+/=_-]+/g, `Basic ${REDACTED}`],
  [/(:\/\/)[^/\s:@"']*:[^/\s@"']+@/g, `$1${REDACTED}@`],
  [/[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,253}\.[A-Za-z]{2,}/g, "[email]"],
];

function scrub(value: string): string {
  let s = value.length > 4000 ? value.slice(0, 4000) : value;
  for (const name of SECRET_ENV) {
    const secret = process.env[name]?.trim();
    if (secret && secret.length >= 8) s = s.split(secret).join(REDACTED);
  }
  for (const [re, to] of PATTERNS) s = s.replace(re, to);
  return s;
}

function truncate(s: string, max: number): string {
  return s.length > max ? `${s.slice(0, max)}…` : s;
}

export function scrubString(value: string, max = MAX_STRING): string {
  return truncate(scrub(value), max);
}

/**
 * Keep `"identifier"` spans. At the first span that isn't one, drop everything up to the LAST
 * such quote: echoed input may itself contain quotes, so pairing them up can't be trusted.
 */
function redactQuoted(s: string, quote: string): string {
  for (let open = s.indexOf(quote); open >= 0; ) {
    const close = s.indexOf(quote, open + 1);
    if (close < 0 || !/^[\w.-]{1,64}$/.test(s.slice(open + 1, close))) {
      const last = s.lastIndexOf(quote);
      return `${s.slice(0, open)}${quote}${REDACTED}${quote}${last > open ? s.slice(last + 1) : ""}`;
    }
    open = s.indexOf(quote, close + 1);
  }
  return s;
}

/**
 * Error messages are the sneaky leak: providers and Postgres echo the offending input back.
 * Drop embedded JSON bodies and every quoted span that isn't a plain identifier (table and
 * column names stay, so database errors remain useful). Heuristic, not a proof.
 */
function scrubErrorMessage(name: string, message: string): string {
  if (name === "SyntaxError" && /JSON/i.test(message)) return "Invalid JSON";
  let s = message.length > 4000 ? message.slice(0, 4000) : message;
  s = s.replace(/[{[]\s*["{][\s\S]*$/, "[body redacted]");
  for (const quote of ['"', "`"]) s = redactQuoted(s, quote);
  s = s.replace(/(^|[\s(=:])'([^']*[\s][^']*)'(?=$|[\s).,:;])/g, `$1'${REDACTED}'`);
  s = s.replace(/\s*\n[\s\S]*$/, " […]");
  return scrubString(s, MAX_ERROR_MESSAGE);
}

function isSensitiveKey(key: string): boolean {
  const k = key.toLowerCase().replace(/[_-]/g, "");
  const words = key.replace(/([a-z0-9])([A-Z])/g, "$1 $2").toLowerCase().split(/[^a-z0-9]+/);
  return SENSITIVE_KEYS.has(k) || words.some((w) => SENSITIVE_WORDS.has(w)) || SENSITIVE_PARTS.some((p) => k.includes(p));
}

export type SerializedError = {
  name: string;
  message: string;
  code?: string | number;
  status?: number;
  stack?: string;
  type?: string;
  provider?: string;
  model?: string;
  operation?: string;
  /** Why a database could not be reached: a value from UNREACHABLE, never free text. */
  reason?: string;
  cause?: unknown;
  errors?: unknown[];
};

// --- provider errors ---------------------------------------------------------------

/**
 * LLM and embedding providers can echo the prompt or document back in an error message, in any
 * wording, so their free text is never logged. Errors are marked where the provider is called;
 * a marked error serializes to the allowlisted fields below and nothing else. The message stays
 * on the object, because the eval harness's retry hints read it. Users get ingestErrors.ts instead.
 */
const PROVIDER = Symbol.for("ragbase.providerError");

export type ProviderInfo = { provider: string; model?: string; status?: number; code?: string | number; type?: string };

export function markProviderError(error: unknown, info: ProviderInfo): Error {
  const err = (typeof error === "object" && error !== null ? error : new Error(String(error))) as Error & {
    [PROVIDER]?: ProviderInfo;
  };
  // First mark wins: the throw site knows the most.
  if (!err[PROVIDER]) Object.defineProperty(err, PROVIDER, { value: info, configurable: true });
  return err;
}

/** A short machine token (error code, type, name) or nothing. */
const token = (v: unknown) => (typeof v === "string" && /^[A-Za-z][\w.-]{0,63}$/.test(v) ? scrubString(v) : undefined);

function serializeProviderError(e: Record<string, unknown>, info: ProviderInfo): SerializedError {
  // SDKs nest the body as `error` (Groq) or `error.error`.
  const body = (e.error ?? {}) as Record<string, unknown>;
  const inner = (body.error ?? body) as Record<string, unknown>;
  const status = info.status ?? (typeof e.status === "number" ? e.status : undefined);
  const code = typeof info.code === "number" ? info.code : (token(info.code) ?? token(e.code) ?? token(inner.code));
  const type = token(info.type) ?? token(e.type) ?? token(inner.type);
  return {
    name: token(e.name) ?? "Error",
    message: "provider request failed",
    provider: info.provider,
    ...(info.model && { model: info.model }),
    ...(status !== undefined && { status }),
    ...(code !== undefined && { code }),
    ...(type && { type }),
  };
}

// --- database errors ---------------------------------------------------------------

/**
 * Postgres messages quote user values ("Failing row contains (...)"), so database errors are
 * allowlisted the same way: name, code and operation, never the message or stack.
 */
const DATABASE = Symbol.for("ragbase.databaseError");

/** Connection failures worth naming. The log gets one of these words, never the text it was found in. */
const UNREACHABLE =
  /\b(ECONNREFUSED|ECONNRESET|ENOTFOUND|EAI_AGAIN|ETIMEDOUT|EHOSTUNREACH|ENETUNREACH|EPIPE|UND_ERR_(?:SOCKET|CONNECT_TIMEOUT|HEADERS_TIMEOUT|BODY_TIMEOUT)|CERT_HAS_EXPIRED|DEPTH_ZERO_SELF_SIGNED_CERT|SELF_SIGNED_CERT_IN_CHAIN|UNABLE_TO_VERIFY_LEAF_SIGNATURE|ERR_TLS_CERT_ALTNAME_INVALID)\b/;

/**
 * supabase-js reports a request that never got an answer with an empty `code`, and leaves the cause only
 * in its text. An error that has a code came from Postgres or PostgREST and needs no reason.
 */
function unreachableReason(error: unknown): string | undefined {
  const { code, message, details } = (error ?? {}) as Record<string, unknown>;
  if (code) return undefined;
  const text = `${message ?? ""}\n${details ?? ""}`;
  return UNREACHABLE.exec(text)?.[1] ?? (/^TimeoutError:/.test(text) ? "timeout" : /^AbortError:/.test(text) ? "aborted" : undefined);
}

/**
 * Build the error to throw for a failed database call. The message still reaches callers that
 * show it (`devDetails`); only the log view is restricted.
 */
export function databaseError(operation: string, cause: { code?: string; message?: string } | null, message: string): Error {
  const error = new Error(message, { cause });
  Object.defineProperty(error, DATABASE, { value: { operation, code: cause?.code, reason: unreachableReason(cause) } });
  return error;
}

function serializeDatabaseError(code: unknown, operation?: string, reason?: string): SerializedError {
  return {
    name: "DatabaseError",
    message: "database request failed",
    ...(typeof code === "string" && /^\w{1,32}$/.test(code) && { code }),
    ...(operation && { operation }),
    ...(reason && { reason }),
  };
}

/** Safe view of anything thrown: Error instances, PostgREST-style objects, strings. */
export function serializeError(error: unknown, depth = 0, seen = new WeakSet<object>()): SerializedError {
  if (typeof error !== "object" || error === null) {
    return { name: "NonError", message: scrubErrorMessage("NonError", String(error)) };
  }
  if (seen.has(error) || depth >= MAX_DEPTH) return { name: "Error", message: "[truncated]" };
  seen.add(error);

  const e = error as Record<string, unknown>;
  const info = (error as { [PROVIDER]?: ProviderInfo })[PROVIDER];
  if (info) return serializeProviderError(e, info);
  const db = (error as { [DATABASE]?: { operation: string; code?: string; reason?: string } })[DATABASE];
  if (db) return serializeDatabaseError(db.code, db.operation, db.reason);
  // A raw PostgREST error object, as supabase-js returns it.
  if ("details" in e && "hint" in e) return serializeDatabaseError(e.code, undefined, unreachableReason(e));
  const name = typeof e.name === "string" && e.name ? e.name : "Error";
  const rawMessage = typeof e.message === "string" ? e.message : "";
  const out: SerializedError = { name: scrubString(name, 80), message: scrubErrorMessage(name, rawMessage) };
  if (typeof e.code === "number") out.code = e.code;
  else if (typeof e.code === "string") out.code = scrubString(e.code, 80);
  if (typeof e.status === "number") out.status = e.status;
  if (typeof e.stack === "string") {
    // The stack header repeats the raw message, so keep only the frames that follow it.
    const at = rawMessage ? e.stack.indexOf(rawMessage) : -1;
    const frames = (at >= 0 ? e.stack.slice(at + rawMessage.length) : e.stack)
      .split("\n")
      .filter((line) => /^\s+at /.test(line))
      .slice(0, 12);
    if (frames.length) out.stack = scrub(frames.map((f) => f.trim()).join("\n"));
  }
  if (e.cause !== undefined && e.cause !== null) out.cause = serializeError(e.cause, depth + 1, seen);
  if (Array.isArray(e.errors)) out.errors = e.errors.slice(0, 5).map((x) => serializeError(x, depth + 1, seen));
  return out;
}

const ERROR_KEYS = new Set(["err", "error", "cause", "reason"]);

function walk(value: unknown, depth: number, seen: WeakSet<object>): unknown {
  if (typeof value === "string") return scrubString(value);
  if (typeof value === "bigint") return value.toString();
  if (typeof value === "function" || typeof value === "symbol") return undefined;
  if (typeof value !== "object" || value === null) return value;
  if (value instanceof Error) return serializeError(value, depth, seen);
  if (value instanceof Date) return value;
  if (ArrayBuffer.isView(value) || value instanceof ArrayBuffer) return "[binary]";
  if (seen.has(value)) return "[circular]";
  if (depth >= MAX_DEPTH) return "[truncated]";
  seen.add(value);

  let out: unknown;
  if (Array.isArray(value)) {
    out = value.slice(0, MAX_ITEMS).map((v) => walk(v, depth + 1, seen));
  } else {
    const obj: Fields = {};
    for (const key of Object.keys(value)) {
      const safeKey = scrubString(key, 100);
      try {
        const v = (value as Fields)[key];
        if (v === undefined) continue;
        if (isSensitiveKey(key)) obj[safeKey] = v === null ? null : REDACTED;
        else if (ERROR_KEYS.has(key) && v !== null) obj[safeKey] = serializeError(v, depth + 1, seen);
        else obj[safeKey] = walk(v, depth + 1, seen);
      } catch {
        obj[safeKey] = "[unreadable]";
      }
    }
    out = obj;
  }
  seen.delete(value); // only true ancestors count as cycles
  return out;
}

export function redact(value: unknown): unknown {
  return walk(value, 0, new WeakSet());
}

// --- request context -------------------------------------------------------------

export type RequestContext = {
  requestId: string;
  route: string;
  method: string;
  userId?: string;
  startedAt?: number;
  /** Extra fields for the completion line. */
  fields?: Fields;
  /** The handler returned a stream and will log completion itself. */
  deferred?: boolean;
};

const storage = new AsyncLocalStorage<RequestContext>();

export function runWithRequestContext<T>(ctx: RequestContext, fn: () => T): T {
  ctx.startedAt ??= Date.now();
  return storage.run(ctx, fn);
}

export function currentRequestContext(): RequestContext | undefined {
  return storage.getStore();
}

/** Capture the current context for callbacks the runtime invokes from outside it (stream pull/cancel). */
export function bindRequestContext(): <T>(fn: () => T) => T {
  // A snapshot of every async store, not only ours: Next's `after()` needs its request scope too.
  const snapshot = AsyncLocalStorage.snapshot();
  return (fn) => snapshot(fn);
}

export function setLogUser(userId: string): void {
  const ctx = storage.getStore();
  if (ctx) ctx.userId = userId;
}

export function addLogFields(fields: Fields): void {
  const ctx = storage.getStore();
  if (ctx) ctx.fields = { ...ctx.fields, ...fields };
}

/** Accept a sane caller-supplied id (for cross-service tracing), otherwise mint one. */
export function resolveRequestId(inbound: string | null | undefined): string {
  return inbound && /^[A-Za-z0-9._:-]{8,128}$/.test(inbound) ? inbound : crypto.randomUUID();
}

/** The one "request completed" line per request. */
export function logCompletion(status: number, fields: Fields = {}): void {
  const ctx = storage.getStore();
  const outcome = fields.outcome;
  const level: LogLevel =
    status >= 500 || outcome === "error" ? "error" : status === 429 || outcome === "aborted" ? "warn" : "info";
  logger[level]("request completed", {
    status,
    durationMs: ctx?.startedAt ? Date.now() - ctx.startedAt : undefined,
    ...ctx?.fields,
    ...fields,
  });
}

/**
 * For streaming responses: suppress the completion line at return time and get a function that
 * writes it when the stream ends. Safe to call from any context; only the first call logs.
 */
export function deferCompletion(): (fields?: Fields) => void {
  const ctx = storage.getStore();
  if (ctx) ctx.deferred = true;
  const run = bindRequestContext();
  let done = false;
  return (fields) => {
    if (done) return;
    done = true;
    run(() => logCompletion(200, fields));
  };
}

// --- output ----------------------------------------------------------------------

function threshold(): number {
  const configured = process.env.LOG_LEVEL?.trim().toLowerCase();
  if (configured && configured in ORDER) return ORDER[configured as LogLevel];
  return process.env.NODE_ENV === "production" ? ORDER.info : ORDER.debug;
}

function emit(level: LogLevel, msg: string, fields?: Fields): void {
  if (ORDER[level] < threshold()) return;
  const sink = level === "error" ? console.error : level === "warn" ? console.warn : console.log;
  try {
    const ctx = storage.getStore();
    const head = { time: new Date().toISOString(), level, msg: scrubString(msg) };
    const record = {
      ...head, // first for readable key order, and again below so fields can't overwrite it
      ...(redact(fields ?? {}) as Fields),
      ...head,
      // Context last: callers can't overwrite the correlation fields.
      ...(ctx && { requestId: ctx.requestId, route: ctx.route, method: ctx.method }),
      ...(ctx?.userId && { userId: ctx.userId }),
    };
    if (process.env.NODE_ENV === "production") {
      sink(JSON.stringify(record));
      return;
    }
    const { time, level: _level, msg: message, ...rest } = record;
    const extra = Object.keys(rest).length ? ` ${JSON.stringify(rest)}` : "";
    sink(`${time.slice(11, 23)} ${level.toUpperCase().padEnd(5)} ${message.replace(/\n/g, "\\n")}${extra}`);
  } catch {
    sink(`[logger] could not serialize a ${level} record`);
  }
}

export const logger = {
  debug: (msg: string, fields?: Fields) => emit("debug", msg, fields),
  info: (msg: string, fields?: Fields) => emit("info", msg, fields),
  warn: (msg: string, fields?: Fields) => emit("warn", msg, fields),
  error: (msg: string, fields?: Fields) => emit("error", msg, fields),
};
