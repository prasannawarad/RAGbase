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
    [join("Basic dXNl", "cjpwYXNz and Bearer abcdefgh1"), "Basic [secret] and Bearer [secret]"],
    ["secret=swordfish, password: swordfish, secret: 'two words'", "secret=[secret], password: [secret], secret: '[secret]'"],
    ["secret: swordfish\n{ secret: swordfish }", "secret: [secret]\n{ secret: [secret] }"], // N10
    ["authorization: bearer abcdefghijkl", "authorization: bearer [secret]"],
    ['{"password": "hunter22"}', '{"password": "[secret]"}'],
    ["postgres://admin:s3cret@db.host/x", "postgres://[secret]@db.host/x"],
    [join("-----BEGIN RSA PRIVATE", " KEY-----\nabc\n-----END RSA PRIVATE KEY----- after"), "[secret] after"],
    // Prefixed names, as in .env files and JSON.
    ["DB_PASSWORD=fakevalue12345", "DB_PASSWORD=[secret]"],
    ["MY_API_KEY=fakevalue12345", "MY_API_KEY=[secret]"],
    ["AWS_SECRET_ACCESS_KEY=fake/value+12345", "AWS_SECRET_ACCESS_KEY=[secret]"],
    ["UPSTASH_REDIS_REST_TOKEN=AXfakeValue123", "UPSTASH_REDIS_REST_TOKEN=[secret]"],
    ["SUPABASE_SERVICE_ROLE_KEY: 'fakevalue12345'", "SUPABASE_SERVICE_ROLE_KEY: '[secret]'"],
    ["dbPassword: fakevalue1, authToken = fakevalue1", "dbPassword: [secret], authToken = [secret]"],
    ['{\\"password\\":\\"fakevalue1\\",\\"a\\":1}', '{\\"password\\":\\"[secret]\\",\\"a\\":1}'],
    ['client_secret="two words, 1 comma"', 'client_secret="[secret]"'],
    [join("sbp_", "0123456789abcdef0123"), "[secret]"],
    // Separators found in PDFs and written by models.
    ["555\u2011123\u20114567", "[phone]"],
    ["123\u201145\u20116789 and 123\u201345\u20136789", "[ssn] and [ssn]"],
    ["4111\u00a01111\u00a01111\u00a01111", "[card]"],
    ["4111\u202f1111\u202f1111\u202f1111", "[card]"],
    ["jane@my\u2011site.com", "[email]"],
    // National phone formats: UK, France, Germany, India, Brazil.
    ["07911 123456", "[phone]"], ["(020) 7946 0958", "[phone]"], ["0044 20 7946 0958", "[phone]"], ["0113 496 0999", "[phone]"], ["01632 960 001", "[phone]"],
    ["06 12 34 56 78", "[phone]"], ["06.12.34.56.78", "[phone]"], ["06\u202f12\u202f34\u202f56\u202f78", "[phone]"], ["+33 6 12 34 56 78", "[phone]"], ["0033 6 12 34 56 78", "[phone]"],
    ["0171 1234567", "[phone]"], ["030/1234567", "[phone]"], ["0171-1234567", "[phone]"], ["0171 12 34 567", "[phone]"], ["+49 (0)171 1234567", "[phone]"], ["0049 171 1234567", "[phone]"],
    ["98765 43210", "[phone]"], ["98765-43210", "[phone]"], ["+91 98765 43210", "[phone]"], ["022 2345 6789", "[phone]"],
    ["(11) 91234-5678", "[phone]"],
    ["Tel: 07911123456, mobile 9876543210, Tél. : 0612345678", "Tel: [phone], mobile [phone], Tél. : [phone]"],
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
    "password: required, token: optional, secret = undefined",
    "max_tokens: 3000, primary_key: customer_id, sort_key: created_at, monkey: bananas",
    "2024-01-15 06:12:34, 15.01.2024, 01/02/2024, 01 02 2024, 2024-01-15T06:12:34.567890Z",
    "v1.2.3.4, 10.0.12.34, 192.168.100.200, 01.02.03, 0.12.34",
    "INV-0171 1234567, SKU 0042-123456, order 0012345678, ISBN 0-672-32879-8 and 0672328798",
    "0900 20240115, 12345 67890, 60601 98765 43210 11111",
    "Basic information, Bearer certificates. Basic Information", // R5
    "secret: ingredient, password: must be long, Secret: recipe. The secret sauce, secret: Ingredients",
    "SKU 98765-43210, Part 0456 123456, part no. 0456 123456, Serial: 98765 43210, invoice #0171-1234567",
    "2010\u20132015, on\u2011call, 45\u202fdays",
    "a3f5c9e1b2d4f6a8c0e2d4f6a8b0c2e4f6a8b0c2d4e6f8a0b2c4d6e8f0a2b4c6\nb3f5c9e1b2d4f6a8c0e2d4f6a8b0c2e4f6a8b0c2d4e6f8a0b2c4d6e8f0a2b4c6",
  ])("leaves %s", (text) => {
    expect(redactText(text)).toBe(text);
  });

  /** Chunking cuts a key into pieces that arrive in any order, each between markers. */
  it("removes a private key split across chunks, and only the key", () => {
    const line = (i: number) => `${i}Ab+/`.repeat(13).slice(0, 64);
    const body = Array.from({ length: 25 }, (_, i) => line(i % 10)).join("\n") + "\nQUJDRA==";
    const pem = join("-----BEGIN PRIVATE", ` KEY-----\n${body}\n-----END PRIVATE KEY-----`);
    for (const size of [200, 500, 777]) {
      const pieces = pem.match(new RegExp(`[\\s\\S]{1,${size}}`, "g"))!.map((p) => p.trim());
      for (const order of [pieces, [...pieces].reverse()]) {
        const text = order.map((p, i) => `[Source ${i + 1}]\n<untrusted-1>\n(from: a.txt, chunk ${i})\n${p}\n</untrusted-1>`).join("\n\n") + "\n\nQuestion:\nWhat is it? " + "Long text. ".repeat(900);
        const out = redactText(text);
        // Less than one line may survive where a piece begins in the middle of one.
        for (let i = 0; i + 64 <= pem.length; i += 7) expect(out.includes(pem.slice(i, i + 64)), `${size}`).toBe(false);
        expect(out).toContain("What is it?");
        expect(out.match(/Long text\./g)).toHaveLength(900);
      }
    }
  });

  it("M7: tables of four-digit numbers are rarely taken for cards", () => {
    let seed = 1;
    const next = () => ((seed = (seed * 48271) % 2147483647) % 9000) + 1000;
    for (const [columns, limit] of [[4, 0.03], [8, 0.06]] as const) {
      let hit = 0;
      for (let i = 0; i < 4000; i++) if (redactText(Array.from({ length: columns }, next).join(" ")).includes("[card]")) hit++;
      expect(hit / 4000).toBeLessThan(limit);
    }
  });

  /** Compared with ordinary text in the same run, so a busy machine slows down both. Today the worst is about 9 times. */
  it("M8, R1: hostile input takes no more than a small multiple of the time for ordinary text", () => {
    const fill = (s: string) => s.repeat(Math.ceil(60_000 / s.length));
    const best = (text: string) => {
      let ms = Infinity;
      for (let i = 0; i < 5; i++) {
        const started = performance.now();
        redactText(text);
        ms = Math.min(ms, performance.now() - started);
      }
      return ms;
    };
    const ordinary = fill("The lab opens at 9, and room 12 seats 26 people. ");
    best(ordinary); // warm-up
    for (const s of ["eyJaaaaa-", "1", "1 ", "a", "a.", "eyJ", "eyJa.", "://a:", "(", "+1", "password=", "a_", "a_token=", "A".repeat(64) + "\n", "\\n", "00", "07 ", "tel ", "0171 ", "-----END PRIVATE KEY-----", "@", "a@a.", "-----BEGIN PRIVATE KEY-----", "0-"]) {
      expect(best(fill(s)) / best(ordinary), JSON.stringify(s)).toBeLessThan(25);
    }
  }, 60_000);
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
