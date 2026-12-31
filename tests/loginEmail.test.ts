/** Runs the real Supabase client over a fake fetch, so the error shapes are the library's own. */
import { createClient } from "@supabase/supabase-js";
import { describe, expect, it } from "vitest";
import { signInWithEmail, signUpWithEmail } from "@/app/login/email";

const client = (fetch: typeof globalThis.fetch) =>
  createClient("http://auth.invalid", "anon", { auth: { persistSession: false, autoRefreshToken: false }, global: { fetch } });
const answers = (status: number, body: unknown) =>
  client(async () => new Response(JSON.stringify(body), { status, headers: { "content-type": "application/json" } }));
const fails = (error: Error) => client(async () => Promise.reject(error));

const credentials = { email: "a@example.invalid", password: "password123" };
const actions = [
  ["sign in", (c: ReturnType<typeof client>) => signInWithEmail(c, credentials)],
  ["sign up", (c: ReturnType<typeof client>) => signUpWithEmail(c, { ...credentials, redirectTo: "http://app.invalid/auth/callback" })],
] as const;

describe.each(actions)("email %s", (_name, act) => {
  it.each([
    ["the request times out", fails(new DOMException("signal timed out", "TimeoutError"))],
    ["the network fails", fails(new TypeError("Failed to fetch"))],
    ["the server is unavailable", answers(503, { msg: "upstream" })],
    ["the server breaks", answers(500, { msg: "pq: connection refused" })],
  ])("says the service did not answer when %s", async (_case, supabase) => {
    const { error } = await act(supabase);
    expect(error?.message).toBe("The sign-in service did not answer. Please check your connection and try again in a moment.");
  });

  it("keeps the auth server's own refusal", async () => {
    const { error } = await act(answers(400, { error_code: "invalid_credentials", msg: "Invalid login credentials" }));
    expect(error?.message).toBe("Invalid login credentials");
  });

  it("returns no error on success", async () => {
    const { error } = await act(answers(200, { access_token: "t", refresh_token: "r", expires_in: 3600, user: { id: "u" } }));
    expect(error).toBeNull();
  });
});

describe("sign-up", () => {
  const signUp = (body: unknown, status = 200) => signUpWithEmail(answers(status, body), { ...credentials, redirectTo: "http://app.invalid/cb" });
  const user = { id: "u", email: credentials.email, aud: "authenticated" };

  it("is signed in at once when the project does not confirm emails", async () => {
    expect(await signUp({ access_token: "t", refresh_token: "r", expires_in: 3600, user })).toEqual({ error: null, signedIn: true });
  });
  it("is not signed in while the email waits for confirmation", async () => {
    expect(await signUp({ ...user, confirmation_sent_at: "2026-12-31T00:00:00Z" })).toEqual({ error: null, signedIn: false });
  });
  it("is not signed in when refused", async () => {
    expect(await signUp({ error_code: "user_already_exists", msg: "User already registered" }, 422)).toMatchObject({ signedIn: false });
  });
});
