import { AsyncLocalStorage } from "node:async_hooks";
import { NextRequest } from "next/server";
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";
import { type Behaviour, fakeSession, SESSION_COOKIE, sessionCookies, startFakeSupabase } from "./helpers/fakeSupabase";

/**
 * Session handling with the REAL @supabase/ssr client against a fake auth server. The library decides
 * by itself when to delete a session, which a mocked client cannot show.
 */

type Jar = Map<string, string>;
const jars = new AsyncLocalStorage<Jar>();

vi.mock("next/headers", () => ({
  cookies: async () => {
    const jar = jars.getStore()!;
    return {
      getAll: () => [...jar].map(([name, value]) => ({ name, value })),
      // Like Next: a cookie set with maxAge 0 is gone.
      set: (name: string, value: string, options?: { maxAge?: number }) =>
        options?.maxAge === 0 ? jar.delete(name) : jar.set(name, value),
    };
  },
}));

let fake: Awaited<ReturnType<typeof startFakeSupabase>>;
let middleware: typeof import("@/middleware").middleware;
let requireUser: typeof import("@/lib/auth").requireUser;
let signout: typeof import("@/app/auth/signout/route").POST;
let callback: typeof import("@/app/auth/callback/route").GET;

beforeAll(async () => {
  fake = await startFakeSupabase();
  vi.stubEnv("SUPABASE_URL", fake.url);
  vi.stubEnv("NEXT_PUBLIC_SUPABASE_URL", fake.url);
  vi.stubEnv("NEXT_PUBLIC_SUPABASE_ANON_KEY", "anon");
  vi.stubEnv("LOG_LEVEL", "silent");
  ({ middleware } = await import("@/middleware"));
  ({ requireUser } = await import("@/lib/auth"));
  ({ POST: signout } = await import("@/app/auth/signout/route"));
  ({ GET: callback } = await import("@/app/auth/callback/route"));
});
afterAll(() => {
  fake.close();
  vi.unstubAllEnvs();
});

const header = (cookies: Record<string, string>) =>
  Object.entries(cookies)
    .map(([k, v]) => `${k}=${v}`)
    .join("; ");
const visit = (path: string, cookies: Record<string, string>) =>
  middleware(new NextRequest(`https://app.example${path}`, { headers: { cookie: header(cookies) } }));
const withJar = async <T>(cookies: Record<string, string>, fn: () => Promise<T>) => {
  const jar: Jar = new Map(Object.entries(cookies));
  return { result: await jars.run(jar, fn), jar };
};

type Session = Parameters<typeof fakeSession>[0];
const refreshFails = (["429", "500", "540", "html403", "hang", "drop"] as Behaviour[]).map(
  (b) => [`refresh ${b}`, { expired: true, refresh: b }] as [string, Session]
);
const userFails = (["429", "500", "hang", "drop"] as Behaviour[]).map(
  (b) => [`user ${b}`, { user: b }] as [string, Session]
);
const OUTAGES = [...refreshFails, ...userFails];
const REFUSALS: [string, Session][] = [
  ["refresh refused", { expired: true, refresh: "refused" }],
  ["refresh refused, chunked", { expired: true, refresh: "refused", pad: 5000 }],
];

describe.concurrent("auth outage: the session is kept", () => {
  it.each(OUTAGES)("middleware serves the app shell and leaves cookies alone (%s)", async (_name, session) => {
    const cookies = sessionCookies(fakeSession(session));
    const page = await visit("/", cookies);
    expect(page.headers.get("location")).toBeNull();
    expect(page.status).toBe(200);
    expect(page.headers.getSetCookie()).toEqual([]);
  });

  it.each(OUTAGES)("middleware forwards the original cookies to the API (%s)", async (_name, session) => {
    const cookies = sessionCookies(fakeSession({ ...session, pad: 5000 }));
    const api = await visit("/api/documents", cookies);
    expect(api.headers.getSetCookie()).toEqual([]);
    expect(api.headers.get("x-middleware-request-cookie")).toBe(header(cookies));
  });

  it.each(OUTAGES)("requireUser answers 503 and leaves cookies alone (%s)", async (_name, session) => {
    const cookies = sessionCookies(fakeSession(session));
    const { result, jar } = await withJar(cookies, () => requireUser(new Request("https://app.example/api/x")));
    expect(result.ok).toBe(false);
    if (!result.ok) {
      expect(result.response.status).toBe(503);
      expect(result.response.headers.get("Retry-After")).toBe("5");
      expect((await result.response.json()).code).toBe("unavailable");
    }
    expect(Object.fromEntries(jar)).toEqual(cookies);
  });
});

describe.concurrent("the auth server refuses the session: it is cleared", () => {
  it.each(REFUSALS)("middleware expires the cookies and redirects (%s)", async (_name, session) => {
    const cookies = sessionCookies(fakeSession(session));
    const res = await visit("/", cookies);
    expect(res.headers.get("location")).toBe("https://app.example/login");
    for (const name of Object.keys(cookies)) expect(res.cookies.get(name)?.maxAge).toBe(0);
  });

  it.each(REFUSALS)("requireUser answers 401 and clears the cookies (%s)", async (_name, session) => {
    const { result, jar } = await withJar(sessionCookies(fakeSession(session)), () =>
      requireUser(new Request("https://app.example/api/x"))
    );
    expect(!result.ok && result.response.status).toBe(401);
    expect(jar.size).toBe(0);
  });

  it("a refused access token is a redirect or a 401, not an outage", async () => {
    const cookies = sessionCookies(fakeSession({ user: "refused" }));
    expect((await visit("/", cookies)).headers.get("location")).toBe("https://app.example/login");
    const { result } = await withJar(cookies, () => requireUser(new Request("https://app.example/api/x")));
    expect(!result.ok && result.response.status).toBe(401);
  });
});

describe.concurrent("no session cookies", () => {
  it.each([{}, { [`${SESSION_COOKIE}-code-verifier`]: "v" }, { other: "1" }] as Record<string, string>[])(
    "pages redirect to /login (%o)",
    async (cookies) => {
      expect((await visit("/", cookies)).headers.get("location")).toBe("https://app.example/login");
    }
  );
});

describe.concurrent("sign-out", () => {
  it.each<[string, Session]>([
    ["working", {}],
    ["chunked cookie", { pad: 5000 }],
    ["logout 500", { user: "500" }],
    ["logout hangs", { user: "hang" }],
    ["expired token, refresh 500", { expired: true, refresh: "500" }],
    ["expired token, refresh 429", { expired: true, refresh: "429" }],
    ["expired token, refresh hangs", { expired: true, refresh: "hang", pad: 5000 }],
  ])("always clears the session and redirects within 3 s (%s)", async (_name, session) => {
    const cookies = { ...sessionCookies(fakeSession(session)), [`${SESSION_COOKIE}-code-verifier`]: "v", other: "1" };
    const started = Date.now();
    const { result, jar } = await withJar(cookies, () => signout(new Request("https://app.example/auth/signout", { method: "POST" })));
    expect(Date.now() - started).toBeLessThan(3_000);
    expect(result.status).toBe(303);
    expect(result.headers.get("location")).toBe("/login");
    expect([...jar.keys()]).toEqual(["other"]);
  });

  it("clears chunks that a refresh added during sign-out", async () => {
    // The refreshed session is larger than the original, so it is stored under new names.
    const cookies = sessionCookies(fakeSession({ expired: true }));
    const { jar } = await withJar(cookies, () => signout(new Request("https://app.example/auth/signout", { method: "POST" })));
    expect(jar.size).toBe(0);
  });

  it("is not held up by the middleware's own session check", async () => {
    const res = await visit("/auth/signout", sessionCookies(fakeSession({ user: "hang", refresh: "hang", expired: true })));
    expect(res.headers.getSetCookie()).toEqual([]);
    expect(res.status).toBe(200);
  }, 1_000);
});

describe.concurrent("/auth/callback", () => {
  it.each([
    "",
    "?next=//evil.com",
    "?next=/%5Cevil.com",
    "?next=https://evil.com&redirect_to=https://evil.com",
    "?code=bad&next=https://evil.com",
  ])("redirects to a fixed relative path (%s)", async (query) => {
    // 0.0.0.0 is what request.url says when the server binds to every interface.
    const { result } = await withJar({}, () => callback(new Request(`http://0.0.0.0:3000/auth/callback${query}`)));
    expect(result.headers.get("location")).toBe("/login?error=confirmation_failed");
  });

  it("goes to / after a successful exchange", async () => {
    const jar = { [`${SESSION_COOKIE}-code-verifier`]: `base64-${Buffer.from('"verifier"').toString("base64url")}` };
    const { result } = await withJar(jar, () => callback(new Request("http://0.0.0.0:3000/auth/callback?code=good&next=//evil.com")));
    expect(result.headers.get("location")).toBe("/");
  });
});
