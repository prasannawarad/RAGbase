import { createServerClient } from "@supabase/ssr";
import { NextResponse, type NextRequest } from "next/server";
import { logger } from "@/lib/logger";
import { isRefusal, trackRefresh } from "@/lib/security/authFailure";
import { withAuthTimeout } from "@/lib/security/authTimeout";
import { isSessionCookie, SESSION_COOKIE_OPTIONS } from "@/lib/security/cookies";
import { buildCsp, createNonce } from "@/lib/security/csp";
import { normalizeSupabaseUrl } from "@/lib/supabase/url";

/**
 * Runs on every page request (not static assets):
 *  1. Refreshes the Supabase session so cookies don't expire mid-use.
 *  2. Sends signed-out visitors to /login.
 *  3. Sets the Content-Security-Policy with a per-request nonce.
 *
 * /api/* is deliberately NOT redirected — API routes answer 401 JSON themselves via
 * requireUser(), because a redirect is the wrong response for fetch() callers.
 *
 * When the auth server cannot be reached, a visitor who has a session gets the page anyway: pages are
 * client-rendered shells with no user data, and every API route still runs requireUser(). Sending them to
 * /login instead would invite a guest to start a new account and lose their documents.
 *
 * Every return goes through finish(). A response built any other way would drop the refreshed session
 * cookies, and because refresh tokens are single-use that signs the user out.
 */

const PUBLIC_PREFIXES = ["/login", "/auth/"];

/** Must answer even when Supabase does not, and need no session check: sign-out and callback handle their own. */
const needsNoSession = (pathname: string) => pathname === "/api/health" || pathname.startsWith("/auth/");

type CookieToSet = Parameters<NextResponse["cookies"]["set"]>;

export async function middleware(request: NextRequest) {
  const nonce = createNonce();
  const csp = buildCsp({
    nonce,
    supabaseUrl: process.env.NEXT_PUBLIC_SUPABASE_URL,
    isDev: process.env.NODE_ENV === "development",
  });
  const sessionCookies = new Map<string, CookieToSet>();
  const sessionHeaders = new Headers();

  const finish = (response: NextResponse) => {
    sessionCookies.forEach((cookie) => response.cookies.set(...cookie));
    sessionHeaders.forEach((value, name) => response.headers.set(name, value));
    response.headers.set("Content-Security-Policy", csp);
    return response;
  };
  /** Continue to the route. Built late so it forwards the refreshed cookies, not the ones that arrived. */
  const proceed = () => {
    const headers = new Headers(request.headers);
    headers.set("x-nonce", nonce); // read by layout.tsx
    headers.set("Content-Security-Policy", csp); // Next reads the nonce for its own scripts from here
    return finish(NextResponse.next({ request: { headers } }));
  };
  const redirectTo = (pathname: string) => {
    const target = request.nextUrl.clone();
    target.pathname = pathname;
    target.search = "";
    return finish(NextResponse.redirect(target));
  };

  const { pathname } = request.nextUrl;
  if (needsNoSession(pathname)) return proceed();

  const url = normalizeSupabaseUrl(process.env.SUPABASE_URL) ?? normalizeSupabaseUrl(process.env.NEXT_PUBLIC_SUPABASE_URL);
  const anon = process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY?.trim();
  // Not configured (fresh clone): let the app render; the UI surfaces the config error.
  if (!url || !anon) return proceed();

  const hasSession = request.cookies.getAll().some(({ name }) => isSessionCookie(name));
  const refresh = trackRefresh();
  const supabase = createServerClient(url, anon, {
    cookieOptions: SESSION_COOKIE_OPTIONS,
    global: { fetch: refresh.fetch },
    cookies: {
      getAll: () => request.cookies.getAll(),
      setAll: (list, headers) => {
        if (refresh.failed()) return; // keep the session through an auth outage
        for (const { name, value, options } of list) {
          request.cookies.set(name, value);
          sessionCookies.set(name, [name, value, options]);
        }
        // no-store: a CDN must never cache a response that carries someone's session.
        for (const [name, value] of Object.entries(headers ?? {})) sessionHeaders.set(name, value);
      },
    },
  });

  // Do not run code between createServerClient and getUser() — it refreshes the cookies.
  const { user, unavailable } = await withAuthTimeout(supabase.auth.getUser()).then(
    ({ data, error }) => {
      if (error && !isRefusal(error)) logger.warn("middleware: session check failed", { err: error });
      return { user: data.user, unavailable: Boolean(error && !isRefusal(error)) };
    },
    (err: unknown) => {
      logger.warn("middleware: session check failed", { err });
      return { user: null, unavailable: true };
    }
  );
  if (unavailable && hasSession) return proceed();

  const isApi = pathname.startsWith("/api/");
  const isPublic = PUBLIC_PREFIXES.some((p) => pathname === p || pathname.startsWith(p));

  if (!user && !isApi && !isPublic) return redirectTo("/login");
  if (user && pathname === "/login" && !user.is_anonymous) return redirectTo("/");

  return proceed();
}

export const config = {
  matcher: ["/((?!_next/static|_next/image|favicon.svg|icon.svg|.*\\.(?:svg|png|jpg|jpeg|gif|webp|ico)$).*)"],
};
