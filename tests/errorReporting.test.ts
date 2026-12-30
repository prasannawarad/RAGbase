import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { parseDsn, reportError } from "@/lib/errorReporting";
import { runWithRequestContext, setLogUser } from "@/lib/logger";

const fetchMock = vi.fn();

beforeEach(() => {
  fetchMock.mockReset().mockResolvedValue(new Response("{}"));
  vi.stubGlobal("fetch", fetchMock);
  for (const m of ["log", "warn", "error"] as const) vi.spyOn(console, m).mockImplementation(() => {});
});
afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

describe("parseDsn", () => {
  it("builds the envelope endpoint, including a path prefix", () => {
    expect(parseDsn("https://abc@o1.ingest.sentry.io/42")).toEqual({
      url: "https://o1.ingest.sentry.io/api/42/envelope/", key: "abc",
    });
    expect(parseDsn("https://abc@host.test/sentry/7")?.url).toBe("https://host.test/sentry/api/7/envelope/");
  });
  it.each(["", "nonsense", "https://o1.ingest.sentry.io/42", "https://abc@host.test/"])("rejects %j", (d) => {
    expect(parseDsn(d)).toBeNull();
  });
});

describe("reportError", () => {
  it("is a no-op without SENTRY_DSN", async () => {
    vi.stubEnv("SENTRY_DSN", "");
    await reportError("boom", new Error("x"));
    expect(fetchMock).not.toHaveBeenCalled();
  });

  it("sends a scrubbed event without PII", async () => {
    vi.stubEnv("SENTRY_DSN", "https://abc@o1.ingest.sentry.io/42");
    await runWithRequestContext({ requestId: "req-12345678", route: "/api/x", method: "POST" }, async () => {
      setLogUser("user-secret-id");
      await reportError("failed", new Error('bad value "my private sentence" for jane@example.com'), {
        query: "my private sentence",
      });
    });
    const [url, init] = fetchMock.mock.calls[0]!;
    expect(url).toBe("https://o1.ingest.sentry.io/api/42/envelope/");
    const body = String(init.body);
    expect(body).not.toContain("private sentence");
    expect(body).not.toContain("jane@example.com");
    expect(body).not.toContain("user-secret-id");
    const [header, item, event] = body.trim().split("\n").map((l) => JSON.parse(l));
    expect(header.event_id).toBe(event.event_id);
    expect(item.type).toBe("event");
    expect(event.tags).toMatchObject({ requestId: "req-12345678", route: "/api/x" });
    expect(event.exception.values[0].type).toBe("Error");
    expect(event.exception.values[0].stacktrace.frames.length).toBeGreaterThan(0);
    expect(init.signal).toBeDefined();
  });

  it("never throws when Sentry is unreachable", async () => {
    vi.stubEnv("SENTRY_DSN", "https://abc@o1.ingest.sentry.io/42");
    fetchMock.mockRejectedValue(new Error("down"));
    await expect(reportError("failed", "a string error")).resolves.toBeUndefined();
  });
});
