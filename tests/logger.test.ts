import { afterEach, describe, expect, it, vi } from "vitest";
import {
  addLogFields,
  deferCompletion,
  logger,
  redact,
  resolveRequestId,
  runWithRequestContext,
  scrubString,
  setLogUser,
} from "@/lib/logger";

afterEach(() => {
  vi.unstubAllEnvs();
  vi.restoreAllMocks();
});

function capture() {
  const lines: string[] = [];
  for (const m of ["log", "warn", "error"] as const) {
    vi.spyOn(console, m).mockImplementation((...a: unknown[]) => void lines.push(a.map(String).join(" ")));
  }
  return lines;
}

const SECRET_TEXT = "the merger closes on friday";
const EMAIL = "jane.doe@example.com";
const JWT = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjMifQ.c2lnbmF0dXJlc2lnbmF0dXJl";

describe("redaction", () => {
  it("drops content-bearing and secret keys at any depth, keeps operational ones", () => {
    const out = JSON.stringify(
      redact({
        query: SECRET_TEXT,
        nested: { deeper: [{ prompt: SECRET_TEXT, raw_text: SECRET_TEXT, content: SECRET_TEXT }] },
        headers: { Authorization: "Bearer abc" },
        access_token: "abc123",
        GEMINI_API_KEY: "abc123",
        "api-key": "abc123",
        password: 1234,
        email: EMAIL,
        details: SECRET_TEXT,
        userId: "u-1",
        documentId: "d-1",
        status: 200,
        chunksDone: 3,
      })
    );
    expect(out).not.toContain(SECRET_TEXT);
    expect(out).not.toContain("abc123");
    expect(out).not.toContain("1234");
    expect(out).not.toContain(EMAIL);
    expect(JSON.parse(out)).toMatchObject({ userId: "u-1", documentId: "d-1", status: 200, chunksDone: 3 });
  });

  it("scrubs emails, JWTs, bearer tokens, provider keys and key= URL params from any string", () => {
    vi.stubEnv("GROQ_API_KEY", "plain-env-secret-value");
    const dirty = [
      `user ${EMAIL}`,
      `jwt ${JWT}`,
      "Authorization: Bearer sk-abcdefghijklmnop",
      "gsk_abcdefghijklmnopqrstuvwxyz012345",
      "AIzaSyAbcdefghijklmnopqrstuvwxyz012345",
      "https://x.test/v1?alt=sse&key=topsecretvalue",
      "redis://default:hunter2pass@host:6379",
      "saw plain-env-secret-value here",
    ].join(" | ");
    const clean = scrubString(dirty);
    for (const s of [EMAIL, JWT, "sk-abcdefghij", "gsk_abc", "AIzaSy", "topsecretvalue", "hunter2pass", "plain-env-secret"]) {
      expect(clean).not.toContain(s);
    }
  });

  it("redacts Error messages, stacks and causes", () => {
    const root = new Error(`invalid input syntax for type uuid: "${SECRET_TEXT}"`);
    const mid = new Error(`provider said 400 {"error":{"failed_generation":"${SECRET_TEXT}"}}`, { cause: root });
    const top = new Error(`request by ${EMAIL} failed\nat ${SECRET_TEXT}`, { cause: mid });
    const out = JSON.stringify(redact({ err: top }));
    expect(out).not.toContain(SECRET_TEXT);
    expect(out).not.toContain(EMAIL);
    const parsed = JSON.parse(out);
    expect(parsed.err.name).toBe("Error");
    expect(parsed.err.stack).toContain("at ");
    expect(parsed.err.cause.cause.message).toContain("invalid input syntax for type uuid");
  });

  it("keeps quoted identifiers so database errors stay useful", () => {
    const out = JSON.stringify(redact({ err: new Error('relation "public.chunks" does not exist') }));
    expect(out).toContain("public.chunks");
  });

  it("never echoes input from JSON parse errors", () => {
    let caught: unknown;
    try {
      JSON.parse("Sensitiveword and more");
    } catch (e) {
      caught = e;
    }
    expect(JSON.stringify(redact({ err: caught }))).not.toContain("Sensitive");
  });

  it("treats a plain PostgREST-style error object as an error", () => {
    const out = JSON.stringify(
      redact({ error: { message: "duplicate key", code: "23505", details: `Key (a)=(${SECRET_TEXT})`, hint: SECRET_TEXT } })
    );
    expect(out).toContain("23505");
    expect(out).not.toContain(SECRET_TEXT);
  });

  it("survives cycles, bigints, typed arrays, deep nesting and throwing getters", () => {
    const a: Record<string, unknown> = { big: BigInt(1), bytes: new Uint8Array(10), fn: () => 1 };
    a.self = a;
    let deep: Record<string, unknown> = { v: SECRET_TEXT };
    for (let i = 0; i < 50; i++) deep = { deep };
    a.deep = deep;
    Object.defineProperty(a, "boom", { enumerable: true, get: () => { throw new Error("no"); } });
    expect(() => JSON.stringify(redact(a))).not.toThrow();
    expect(JSON.stringify(redact(a))).not.toContain(SECRET_TEXT);
  });
});

describe("logger output", () => {
  it("writes one JSON line in production with the request context", async () => {
    vi.stubEnv("NODE_ENV", "production");
    const lines = capture();
    await runWithRequestContext({ requestId: "req-12345678", route: "/api/x", method: "POST" }, async () => {
      setLogUser("user-1");
      logger.warn("something\nodd", { attempt: 2, requestId: "spoofed" });
    });
    expect(lines).toHaveLength(1);
    expect(lines[0]).not.toContain("\n");
    expect(JSON.parse(lines[0]!)).toMatchObject({
      level: "warn", msg: "something\nodd", requestId: "req-12345678", route: "/api/x", userId: "user-1", attempt: 2,
    });
  });

  it("is human-readable in development", () => {
    vi.stubEnv("NODE_ENV", "development");
    const lines = capture();
    logger.info("hello", { n: 1 });
    expect(lines[0]).toMatch(/INFO\s+hello .*n/);
    expect(() => JSON.parse(lines[0]!)).toThrow();
  });

  it("honours LOG_LEVEL", () => {
    vi.stubEnv("LOG_LEVEL", "error");
    const lines = capture();
    logger.debug("a");
    logger.info("b");
    logger.warn("c");
    logger.error("d");
    expect(lines).toHaveLength(1);
  });

  it("deferCompletion logs once, inside the request context, even when called from outside it", async () => {
    vi.stubEnv("NODE_ENV", "production");
    const lines = capture();
    let finish!: ReturnType<typeof deferCompletion>;
    await runWithRequestContext({ requestId: "req-aaaaaaaa", route: "/api/s", method: "POST" }, async () => {
      addLogFields({ mode: "stream" });
      finish = deferCompletion();
    });
    finish({ outcome: "aborted" });
    finish({ outcome: "completed" });
    expect(lines).toHaveLength(1);
    expect(JSON.parse(lines[0]!)).toMatchObject({
      msg: "request completed", requestId: "req-aaaaaaaa", mode: "stream", outcome: "aborted", level: "warn", status: 200,
    });
    expect(JSON.parse(lines[0]!).durationMs).toBeGreaterThanOrEqual(0);
  });
});

describe("resolveRequestId", () => {
  it("accepts a sane inbound id and replaces anything else", () => {
    expect(resolveRequestId("abc-123_DEF.456:7")).toBe("abc-123_DEF.456:7");
    for (const bad of [null, "", "short", "has space in it", "x".repeat(129), "evil\r\ninjected", '{"a":1}aaaaaaa']) {
      const id = resolveRequestId(bad);
      expect(id).not.toBe(bad);
      expect(id).toMatch(/^[0-9a-f-]{36}$/);
    }
  });
});

describe("adversarial error messages", () => {
  const clean = (message: string) => JSON.stringify(redact({ err: new Error(message) }));

  it.each([
    ['invalid input syntax for type uuid: "a "private sentence" b"'],
    ['bad value "x" then "it has "private sentence" inside'],
    ["unterminated \"private sentence"],
    ["could not parse 'my private sentence' here"],
    ['Upstash failed, command was: ["set","k","private sentence"]'],
    ["first line\nprivate sentence"],
  ])("does not leak from %j", (message) => {
    expect(clean(message)).not.toContain("private sentence");
  });

  it("still keeps several quoted identifiers", () => {
    expect(clean('column "fts" of relation "chunks" does not exist')).toContain("chunks");
  });
});

describe("tester findings", () => {
  it("M1: matches content words inside compound keys, scrubs object keys and stray messages", () => {
    const out = JSON.stringify(
      redact({
        userQuery: SECRET_TEXT, chunkText: SECRET_TEXT, document_text: SECRET_TEXT, promptText: SECRET_TEXT,
        userPrompt: SECRET_TEXT, rawContent: SECRET_TEXT, payload: SECRET_TEXT, title: SECRET_TEXT, name: SECRET_TEXT,
        errors: [{ message: SECRET_TEXT }],
        counts: { [EMAIL]: 1 },
        chunkCount: 2, contextIds: ["c1"], embeddingSource: "gemini", resultCount: 3,
      })
    );
    expect(out).not.toContain(SECRET_TEXT);
    expect(out).not.toContain(EMAIL);
    expect(JSON.parse(out)).toMatchObject({ chunkCount: 2, contextIds: ["c1"], embeddingSource: "gemini", resultCount: 3 });
  });

  it.each([
    "https://a.test/cb#access_token=opaque123value",
    "https://a.test/v?token_hash=opaque123value&type=x",
    "password=opaque123value",
    "client_secret: opaque123value",
    "https://s3.test/o?X-Amz-Signature=opaque123value",
    "apikey: opaque123value",
    "Authorization: Basic opaque123value",
  ])("M2: scrubs %j", (dirty) => {
    expect(scrubString(dirty)).not.toContain("opaque123value");
  });

  it("M9: caller fields cannot overwrite time, level or msg", () => {
    vi.stubEnv("NODE_ENV", "production");
    const lines = capture();
    logger.warn("real", { time: "then", level: "debug", msg: "fake" });
    const r = JSON.parse(lines[0]!);
    expect(r).toMatchObject({ level: "warn", msg: "real" });
    expect(r.time).not.toBe("then");
  });
});
