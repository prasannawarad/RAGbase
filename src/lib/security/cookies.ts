import type { CookieOptionsWithName } from "@supabase/ssr";

/**
 * Flags for the Supabase session cookies, shared by the browser, request and middleware clients so a
 * refresh in one place cannot weaken a cookie written by another.
 *
 * httpOnly is false because it has to be: the browser client signs in and refreshes tokens itself, so it
 * must read and write these cookies. An XSS could therefore read the session; the CSP is the mitigation.
 */
export const SESSION_COOKIE_OPTIONS: CookieOptionsWithName = {
  path: "/",
  sameSite: "lax",
  secure: process.env.NODE_ENV === "production",
  httpOnly: false,
};

/** The session itself, whole or chunked (`sb-<ref>-auth-token`, `sb-<ref>-auth-token.0`, …). */
export function isSessionCookie(name: string): boolean {
  return /^sb-.+-auth-token(\.\d+)?$/.test(name);
}

/** Everything Supabase Auth stores, including the sign-in helpers (`…-code-verifier`). */
export function isAuthCookie(name: string): boolean {
  return /^sb-.+-auth-token/.test(name);
}
