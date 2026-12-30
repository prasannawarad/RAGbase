import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { redactContent, redactText, traceMask } from "@/lib/llmSecurity/redact";

// Assembled at run time so secret scanners don't flag this file.
const join = (...parts: string[]) => parts.join("");

describe("redactText", () => {
  it.each([
    ["Mail jane.doe+x@example.co.uk now", "Mail [email] now"],
    ["josé@exämple.de", "[email]"],
    ["pay with 4111 1111 1111 1111 please", "pay with [card] please"],
    ["4111-1111-1111-1111", "[card]"],
    ["4111111111111111", "[card]"],
    ["amex 3782 822463 10005", "amex [card]"],
    ["card 4111 1111 1111 1111 12 27 737", "card [card] 12 27 737"],
    ["ref 12 4111 1111 1111 1111", "ref 12 [card]"],
    ["4111 1111 1111 1111 5500 0000 0000 0004", "[card] [card]"],
    ["SSN 078-05-1120.", "SSN [ssn]."],
    ["call +44 20 7946 0958 or (415) 555-2671", "call [phone] or [phone]"],
    ["415.555.2671, 1-415-555-2671", "[phone], [phone]"],
    ["020 7946 0958", "[phone]"],
    [join("key gsk_", "abcdefghijklmnop123"), "key [secret]"],
    [join("AKIA", "ABCDEFGHIJKLMNOP"), "[secret]"],
    [join("eyJhbGciOi", "J9.eyJzdWIiOiIx.c2lnbmF0dXJl"), "[secret]"],
    ["Authorization: Bearer abcdef123456", "Authorization: Bearer [secret]"],
    ['{"password": "hunter22"}', '{"password": "[secret]"}'],
    ["postgres://admin:s3cret@db.host/x", "postgres://[secret]@db.host/x"],
    [join("-----BEGIN RSA PRIVATE", " KEY-----\nabc\n-----END RSA PRIVATE KEY----- after"), "[secret] after"],
  ])("%s", (input, output) => {
    expect(redactText(input)).toBe(output);
  });

  it.each([
    "4111 1111 1111 1112", // fails Luhn
    "Revenue rose 12.5% to $4,200,000 in 2026-12-29",
    "Between 2019 - 2024 we shipped 1 000 000 units",
    "chunk 00000000-0000-4000-8000-000000000001",
    "score 0.7312345678901234567",
    "version 1.2.3, port 54321, order 1234567890",
    "The password policy requires 14 characters",
    "[Source 1] [Source 2]",
  ])("leaves %s", (text) => {
    expect(redactText(text)).toBe(text);
  });

  it("stays fast on hostile input", () => {
    const n = 60_000;
    const started = Date.now();
    for (const s of ["1", "1 ", "a", "a.", "eyJ", "eyJa.", "://a:", "(", "+1", "password=", "@", "a@a.", "-----BEGIN PRIVATE KEY-----", "0-"]) {
      redactText(s.repeat(Math.ceil(n / s.length)));
    }
    expect(Date.now() - started).toBeLessThan(3000);
  });
});

describe("traceMask", () => {
  afterEach(() => vi.unstubAllEnvs());

  it("redacts nested values and keys, and keeps the shape", () => {
    const data = { prompt: { user: "a@b.co" }, list: ["x@y.zz", 7, null, true], "k@k.kk": 1 };
    expect(traceMask({ data })).toEqual({ prompt: { user: "[email]" }, list: ["[email]", 7, null, true], "[email]": 1 });
    expect(data.prompt.user).toBe("a@b.co"); // the caller's object is untouched
    expect(redactContent(undefined)).toBeUndefined();
  });

  it("sends raw content only when explicitly told to", () => {
    for (const v of ["", "false", "1", "yes"]) {
      vi.stubEnv("LANGFUSE_RAW_CONTENT", v);
      expect(traceMask({ data: "a@b.co" })).toBe("[email]");
    }
    vi.stubEnv("LANGFUSE_RAW_CONTENT", "true");
    expect(traceMask({ data: "a@b.co" })).toBe("a@b.co");
  });
});

/** The real Langfuse SDK, down to the HTTP body. */
describe("what leaves the process", () => {
  let sent = "";
  beforeEach(() => {
    vi.resetModules();
    sent = "";
    vi.stubEnv("LANGFUSE_SECRET_KEY", "s");
    vi.stubEnv("LANGFUSE_PUBLIC_KEY", "p");
    vi.stubGlobal("fetch", async (_url: string, init: RequestInit) => {
      sent += String(init.body);
      return new Response(JSON.stringify({ successes: [], errors: [] }), { status: 207 });
    });
  });
  afterEach(() => {
    vi.unstubAllEnvs();
    vi.unstubAllGlobals();
  });

  it("traces, spans, generations and updates are all redacted", async () => {
    const { startTrace, flushTraces } = await import("@/lib/observability");
    const trace = startTrace("t", { input: { prompt: { system: "s", user: "one@x.io MARKER" } } })!;
    trace.span({ name: "s", input: { query: "two@x.io" } }).end({ output: { q: "three@x.io" } });
    trace.generation({ name: "g", input: "four@x.io" }).end({ output: "five@x.io" });
    trace.event({ name: "e", output: { queries: ["six@x.io"] } });
    trace.update({ output: { text: "seven@x.io" } });
    await flushTraces();
    expect(sent).toContain("MARKER");
    expect(sent).not.toContain("@x.io");
    expect(sent.match(/\[email\]/g)!.length).toBe(7);
  });
});
