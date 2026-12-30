import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { NextRequest } from "next/server";

type Cookie = { name: string; value: string; options: Record<string, unknown> };
type SetAll = (list: Cookie[], headers: Record<string, string>) => void;

/** What the fake Supabase does during getUser(): refresh (call setAll) and report a user. */
const fake = vi.hoisted(() => ({
  user: null as null | { id: string; is_anonymous?: boolean },
  refreshes: [] as string[][],
  /** "hang" never settles; "throw" rejects. Both happen after any refreshes. */
  failure: null as null | "hang" | "throw",
  getUserCalls: 0,
  cookieOptions: undefined as undefined | Record<string, unknown>,
}));

vi.mock("@supabase/ssr", () => ({
  createServerClient: (
    _url: string,
    _key: string,
    opts: { cookieOptions: Record<string, unknown>; cookies: { setAll: SetAll } }
  ) => {
    fake.cookieOptions = opts.cookieOptions;
    return {
      auth: {
        getUser: async () => {
          fake.getUserCalls++;
          for (const names of fake.refreshes) {
            opts.cookies.setAll(
              names.map((name) => ({ name, value: "new", options: { ...opts.cookieOptions, maxAge: 60 } })),
              { "Cache-Control": "private, no-store" }
            );
          }
          if (fake.failure === "hang") await new Promise(() => {});
          if (fake.failure === "throw") throw new Error("boom");
          return { data: { user: fake.user } };
        },
      },
    };
  },
}));

async function run(path: string, init: { method?: string; headers?: Record<string, string> } = {}) {
  vi.resetModules(); // SESSION_COOKIE_OPTIONS reads NODE_ENV at import
  const { middleware } = await import("@/middleware");
  return middleware(new NextRequest(`https://app.example${path}`, init));
}

beforeEach(() => {
  fake.user = null;
  fake.refreshes = [];
  fake.failure = null;
  fake.getUserCalls = 0;
  vi.stubEnv("NODE_ENV", "production");
  vi.stubEnv("SUPABASE_URL", "");
  vi.stubEnv("NEXT_PUBLIC_SUPABASE_URL", "https://ref.supabase.co");
  vi.stubEnv("NEXT_PUBLIC_SUPABASE_ANON_KEY", "anon");
});
afterEach(() => vi.unstubAllEnvs());

describe("middleware: refreshed session cookies survive every return path", () => {
  const cases = [
    { name: "page", path: "/", user: { id: "u" }, status: 200, location: null },
    { name: "API", path: "/api/documents", user: { id: "u" }, status: 200, location: null },
    { name: "signed-out redirect", path: "/?q=1", user: null, status: 307, location: "https://app.example/login" },
    { name: "signed-in /login redirect", path: "/login", user: { id: "u" }, status: 307, location: "https://app.example/" },
  ];
  it.each(cases)("$name", async ({ path, user, status, location }) => {
    fake.user = user;
    fake.refreshes = [["sb-token.0", "sb-token.1"], ["sb-other"]]; // two setAll calls: neither may be lost
    const res = await run(path);
    expect(res.status).toBe(status);
    expect(res.headers.get("location")).toBe(location);
    expect(res.cookies.getAll().map((c) => c.name)).toEqual(["sb-token.0", "sb-token.1", "sb-other"]);
    expect(res.headers.get("cache-control")).toBe("private, no-store");
    for (const line of res.headers.getSetCookie()) {
      expect(line).toMatch(/; Secure/i);
      expect(line).toMatch(/; SameSite=lax/i);
      expect(line).not.toMatch(/HttpOnly/i); // the browser client must be able to read it
    }
  });

  it("forwards the refreshed cookie to the route", async () => {
    fake.user = { id: "u" };
    fake.refreshes = [["sb-token"]];
    const res = await run("/", { headers: { cookie: "sb-token=old; other=1" } });
    expect(res.headers.get("x-middleware-request-cookie")).toBe("sb-token=new; other=1");
  });

  it("does not require https for cookies outside production", async () => {
    vi.stubEnv("NODE_ENV", "development");
    await run("/login");
    expect(fake.cookieOptions).toMatchObject({ secure: false, sameSite: "lax" });
  });
});

describe("middleware: Supabase does not answer", () => {
  const cookie = { cookie: "sb-token=valid" };

  beforeEach(() => {
    fake.user = { id: "u" };
    fake.failure = "hang";
    vi.useFakeTimers();
    vi.spyOn(console, "error").mockImplementation(() => {});
  });
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  async function runUntilTimeout(path: string) {
    const pending = run(path, { headers: cookie });
    await vi.waitFor(() => expect(fake.getUserCalls).toBe(1));
    await vi.advanceTimersByTimeAsync(3_000);
    return pending;
  }

  it("skips the session check for /api/health but keeps the security headers", async () => {
    const res = await run("/api/health", { headers: cookie });
    expect(fake.getUserCalls).toBe(0);
    expect(res.status).toBe(200);
    expect(res.headers.get("content-security-policy")).toContain("'nonce-");
  });

  it("exempts only the exact health path", async () => {
    expect((await runUntilTimeout("/api/healthz")).status).toBe(200);
    expect(fake.getUserCalls).toBe(1);
  });

  it("passes /api/* through with its cookies, so requireUser() decides", async () => {
    const res = await runUntilTimeout("/api/documents");
    expect(res.status).toBe(200);
    expect(res.headers.get("x-middleware-request-cookie")).toBe("sb-token=valid");
    expect(res.headers.getSetCookie()).toEqual([]);
  });

  it("sends pages to /login without clearing the session cookies", async () => {
    const res = await runUntilTimeout("/");
    expect(res.headers.get("location")).toBe("https://app.example/login");
    expect(res.headers.getSetCookie()).toEqual([]);
    expect(res.headers.get("content-security-policy")).toContain("'nonce-");
  });

  it("renders /login rather than looping", async () => {
    expect((await runUntilTimeout("/login")).headers.get("location")).toBeNull();
  });

  it("keeps cookies that were refreshed before the hang (the old refresh token is spent)", async () => {
    fake.refreshes = [["sb-token"]];
    const res = await runUntilTimeout("/");
    expect(res.cookies.get("sb-token")?.value).toBe("new");
  });

  it("treats a throwing check as signed out", async () => {
    fake.failure = "throw";
    const res = await run("/", { headers: cookie });
    expect(res.headers.get("location")).toBe("https://app.example/login");
    expect(res.headers.getSetCookie()).toEqual([]);
  });
});

describe("middleware: CSP", () => {
  it("sends one nonce to the browser, the layout and Next, ignoring any the client sent", async () => {
    const res = await run("/login", {
      headers: { "x-nonce": "evil", "content-security-policy": "script-src 'nonce-evil'" },
    });
    const csp = res.headers.get("content-security-policy")!;
    const nonce = csp.match(/'nonce-([^']+)'/)![1];
    expect(nonce).not.toBe("evil");
    expect(res.headers.get("x-middleware-request-x-nonce")).toBe(nonce);
    expect(res.headers.get("x-middleware-request-content-security-policy")).toBe(csp);
    expect((await run("/login")).headers.get("content-security-policy")).not.toBe(csp);
  });

  it("is present when Supabase is not configured", async () => {
    vi.stubEnv("NEXT_PUBLIC_SUPABASE_ANON_KEY", "");
    const res = await run("/");
    expect(res.status).toBe(200);
    expect(res.headers.get("content-security-policy")).toContain("'nonce-");
  });

  it("allows the browser's Supabase URL, not the server-only override", async () => {
    vi.stubEnv("SUPABASE_URL", "https://internal.test");
    const csp = (await run("/login")).headers.get("content-security-policy");
    expect(csp).toContain("https://ref.supabase.co");
    expect(csp).not.toContain("internal.test");
  });
});

describe("middleware: CORS preflight", () => {
  it("passes an API preflight through without granting access or redirecting", async () => {
    const res = await run("/api/chat", {
      method: "OPTIONS",
      headers: { origin: "https://evil.test", "access-control-request-method": "POST" },
    });
    expect(res.status).toBe(200);
    expect(res.headers.get("location")).toBeNull();
    expect([...res.headers.keys()].filter((k) => k.startsWith("access-control-"))).toEqual([]);
  });
});
