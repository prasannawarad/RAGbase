import { AuthApiError, AuthRetryableFetchError, AuthSessionMissingError, AuthUnknownError } from "@supabase/auth-js";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const getUserCookie = vi.fn();
const getUserBearer = vi.fn();
const createClientSpy = vi.fn();

vi.mock("@/lib/supabase/request", () => ({
  createRequestClient: async () => ({ auth: { getUser: getUserCookie } }),
}));
vi.mock("@supabase/supabase-js", () => ({
  createClient: (...args: unknown[]) => {
    createClientSpy(...args);
    return { auth: { getUser: getUserBearer } };
  },
}));

import { requireUser } from "@/lib/auth";

const req = (headers: Record<string, string> = {}) => new Request("http://localhost/api/x", { headers });

beforeEach(() => {
  vi.clearAllMocks();
  process.env.SUPABASE_URL = "https://proj.supabase.co";
  process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY = "anon-key";
});

describe("requireUser", () => {
  it("returns 503 not_configured when Supabase env is missing", async () => {
    delete process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY;
    const r = await requireUser(req());
    expect(r.ok).toBe(false);
    if (!r.ok) {
      expect(r.response.status).toBe(503);
      expect((await r.response.json()).code).toBe("not_configured");
    }
  });

  it("returns 401 when the cookie session has no user", async () => {
    getUserCookie.mockResolvedValue({ data: { user: null }, error: null });
    const r = await requireUser(req());
    expect(r.ok).toBe(false);
    if (!r.ok) {
      expect(r.response.status).toBe(401);
      expect((await r.response.json()).code).toBe("unauthorized");
    }
  });

  it("returns 401 when Supabase rejects the token", async () => {
    getUserCookie.mockResolvedValue({ data: { user: null }, error: new AuthApiError("bad jwt", 403, "bad_jwt") });
    const r = await requireUser(req());
    expect(r.ok).toBe(false);
  });

  it("authenticates via the session cookie", async () => {
    getUserCookie.mockResolvedValue({ data: { user: { id: "u1" } }, error: null });
    const r = await requireUser(req());
    expect(r.ok).toBe(true);
    if (r.ok) expect(r.user.id).toBe("u1");
    expect(createClientSpy).not.toHaveBeenCalled();
  });

  it("authenticates via a Bearer token and scopes the client to it (RLS runs as that user)", async () => {
    getUserBearer.mockResolvedValue({ data: { user: { id: "u2" } }, error: null });
    const r = await requireUser(req({ authorization: "Bearer tok123" }));
    expect(r.ok).toBe(true);
    if (r.ok) expect(r.user.id).toBe("u2");
    expect(getUserBearer).toHaveBeenCalledWith("tok123");
    expect(createClientSpy.mock.calls[0]![2]).toMatchObject({
      global: { headers: { Authorization: "Bearer tok123" } },
    });
    expect(getUserCookie).not.toHaveBeenCalled();
  });

  it("returns 401 for an invalid Bearer token without falling back to cookies", async () => {
    getUserBearer.mockResolvedValue({ data: { user: null }, error: new AuthApiError("invalid", 403, "bad_jwt") });
    const r = await requireUser(req({ authorization: "Bearer nope" }));
    expect(r.ok).toBe(false);
    expect(getUserCookie).not.toHaveBeenCalled();
  });
});

describe.each([
  { path: "cookie", getUser: getUserCookie, headers: {} as Record<string, string> },
  { path: "Bearer", getUser: getUserBearer, headers: { authorization: "Bearer tok" } as Record<string, string> },
])("requireUser when the check fails ($path)", ({ getUser, headers }) => {
  async function outcome(pending = requireUser(req(headers))) {
    const r = await pending;
    if (r.ok) return { status: 200, code: null };
    const body = await r.response.json();
    expect(typeof body.error).toBe("string");
    return { status: r.response.status, code: body.code };
  }
  const failWith = (error: unknown) => getUser.mockResolvedValue({ data: { user: null }, error });

  beforeEach(() => {
    vi.spyOn(console, "error").mockImplementation(() => {});
  });
  afterEach(() => {
    vi.useRealTimers();
    vi.restoreAllMocks();
  });

  it("returns 503 unavailable after 3 s when Supabase hangs, even if a user arrives later", async () => {
    vi.useFakeTimers();
    let answerLate!: (v: unknown) => void;
    getUser.mockReturnValue(new Promise((resolve) => (answerLate = resolve)));
    let settled = false;
    const pending = requireUser(req(headers)).finally(() => (settled = true));
    await vi.advanceTimersByTimeAsync(2_999);
    expect(settled).toBe(false);
    await vi.advanceTimersByTimeAsync(1);
    expect(settled).toBe(true);
    answerLate({ data: { user: { id: "late" } }, error: null });
    expect(await outcome(pending)).toEqual({ status: 503, code: "unavailable" });
  });

  it.each([
    ["network failure", new AuthRetryableFetchError("fetch failed", 0)],
    ["gateway error", new AuthRetryableFetchError("bad gateway", 502)],
    ["auth server rate limit", new AuthApiError("slow down", 429, "over_request_rate_limit")],
    ["unreadable reply", new AuthUnknownError("not json", null)],
  ])("returns 503 unavailable on %s", async (_name, error) => {
    failWith(error);
    expect(await outcome()).toEqual({ status: 503, code: "unavailable" });
  });

  it("returns 503 unavailable when getUser throws", async () => {
    getUser.mockRejectedValue(new Error("boom"));
    expect(await outcome()).toEqual({ status: 503, code: "unavailable" });
  });

  it.each([
    ["invalid or expired token", new AuthApiError("invalid JWT", 403, "bad_jwt")],
    ["spent refresh token", new AuthApiError("not found", 400, "refresh_token_not_found")],
    ["missing session", new AuthSessionMissingError()],
  ])("returns 401 for %s", async (_name, error) => {
    failWith(error);
    expect(await outcome()).toEqual({ status: 401, code: "unauthorized" });
  });

  it("leaves no timer behind on success", async () => {
    vi.useFakeTimers();
    getUser.mockResolvedValue({ data: { user: { id: "u" } }, error: null });
    expect(await outcome()).toEqual({ status: 200, code: null });
    expect(vi.getTimerCount()).toBe(0);
  });
});
