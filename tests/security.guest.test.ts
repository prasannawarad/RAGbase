import { createClient, type SupabaseClient } from "@supabase/supabase-js";
import { afterAll, afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { continueAsGuest } from "@/app/login/guest";
import { browserAuthFetch } from "@/lib/security/authFailure";
import { fakeSession, startFakeSupabase } from "./helpers/fakeSupabase";

/** The real auth client, configured like the browser one, with storage we can inspect. */

const KEY = "sb-127-auth-token";
let fake: Awaited<ReturnType<typeof startFakeSupabase>>;

beforeAll(async () => {
  fake = await startFakeSupabase();
});
afterAll(() => fake.close());

function browserClient(session?: Parameters<typeof fakeSession>[0]) {
  const store = new Map<string, string>();
  const stored = session && JSON.stringify(fakeSession(session));
  if (stored) store.set(KEY, stored);
  const supabase: SupabaseClient = createClient(fake.url, "anon", {
    global: { fetch: browserAuthFetch },
    auth: {
      storageKey: KEY,
      persistSession: true,
      autoRefreshToken: false,
      detectSessionInUrl: false,
      storage: {
        getItem: (k) => store.get(k) ?? null,
        setItem: (k, v) => void store.set(k, v),
        removeItem: (k) => void store.delete(k),
      },
    },
  });
  return { supabase, store, stored };
}
const signups = () => fake.calls.filter((c) => c.includes("/signup")).length;

describe("continueAsGuest", () => {
  it("reuses a guest session that still works", async () => {
    const before = signups();
    const { supabase, store, stored } = browserClient({});
    expect(await continueAsGuest(supabase)).toEqual({ error: null });
    expect(signups()).toBe(before);
    expect(store.get(KEY)).toBe(stored);
  });

  it.each([
    ["user 500", { user: "500" }],
    ["user 429", { user: "429" }],
    ["user hangs", { user: "hang" }],
    ["refresh 429", { expired: true, refresh: "429" }],
    ["refresh 540", { expired: true, refresh: "540" }],
    ["refresh hangs", { expired: true, refresh: "hang" }],
  ] as [string, Parameters<typeof fakeSession>[0]][])(
    "keeps the session and creates nobody while the auth server is failing (%s)",
    async (_name, session) => {
      const before = signups();
      const { supabase, store, stored } = browserClient(session);
      expect((await continueAsGuest(supabase)).error?.message).toMatch(/not responding/);
      expect(signups()).toBe(before);
      expect(store.get(KEY)).toBe(stored);
    }
  );

  it("aborts a session check that hangs, so a retry is not queued behind it", async () => {
    const { access_token } = fakeSession({ user: "hang" });
    const headers = { Authorization: `Bearer ${access_token}` };
    await expect(browserAuthFetch(`${fake.url}/auth/v1/user`, { headers })).rejects.toThrow(/timeout|aborted/i);
  });

  it.each([
    ["no session", undefined],
    ["refused access token", { user: "refused" }],
    ["refused refresh token", { expired: true, refresh: "refused" }],
  ] as [string, Parameters<typeof fakeSession>[0]][])("creates a guest when there is nothing to keep (%s)", async (_name, session) => {
    const before = signups();
    const { supabase, store } = browserClient(session);
    expect((await continueAsGuest(supabase)).error).toBeNull();
    expect(signups()).toBe(before + 1);
    expect(store.has(KEY)).toBe(true);
  });

  describe("creating the guest is slow", () => {
    afterEach(() => {
      fake.signupDelay.ms = 0;
    });

    it("says so, then finishes with the one account it asked for", async () => {
      fake.signupDelay.ms = 200;
      const before = signups();
      const { supabase, store } = browserClient();
      const onSlow = vi.fn();
      const done = continueAsGuest(supabase, onSlow, 50);
      await vi.waitFor(() => expect(onSlow).toHaveBeenCalledOnce());
      expect(await done).toEqual({ error: null });
      expect(store.has(KEY)).toBe(true);
      // Clicking again reuses the late account.
      expect(await continueAsGuest(supabase)).toEqual({ error: null });
      expect(signups()).toBe(before + 1);
    });

    it("does not say so when it is fast", async () => {
      const onSlow = vi.fn();
      await continueAsGuest(browserClient().supabase, onSlow, 100);
      await new Promise((r) => setTimeout(r, 150));
      expect(onSlow).not.toHaveBeenCalled();
    });

    it("gives up at the limit with a clear message, and a late answer cannot sign anyone in", async () => {
      fake.signupDelay.ms = 300;
      const realTimeout = AbortSignal.timeout.bind(AbortSignal);
      const spy = vi.spyOn(AbortSignal, "timeout").mockImplementation((ms) => realTimeout(ms / 200)); // 30 s -> 150 ms
      const { supabase, store } = browserClient();
      expect((await continueAsGuest(supabase)).error?.message).toMatch(/could not create a guest workspace/i);
      expect(spy).toHaveBeenCalledWith(30_000);
      spy.mockRestore();
      await new Promise((r) => setTimeout(r, 300));
      expect(store.has(KEY)).toBe(false);
    });
  });
});
