import { createServerClient } from "@supabase/ssr";
import { NextResponse, type NextRequest } from "next/server";
import { SESSION_COOKIE_OPTIONS } from "@/lib/security/cookies";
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
 * Every return goes through finish(). A response built any other way would drop the refreshed session
 * cookies, and because refresh tokens are single-use that signs the user out.
 */

const PUBLIC_PREFIXES = ["/login", "/auth/"];

/** Needs no session, and must answer even when Supabase does not. */
const HEALTH_PATH = "/api/health";

/** Upper bound on the session check, including the library's own refresh retries (up to 30 s). */
const SESSION_TIMEOUT_MS = 3_000;

/**
 * The value, or null if it takes too long or throws. Callers treat null as "not signed in".
 * The lost promise keeps running, but whatever it writes later cannot reach a response already sent.
 */
async function withinTimeout<T>(work: Promise<T>, ms: number): Promise<T | null> {
  let timer: ReturnType<typeof setTimeout> | undefined;
  const timeout = new Promise<null>((resolve) => {
    timer = setTimeout(() => {
      console.error(`[middleware] session check exceeded ${ms} ms; continuing as signed out`);
      resolve(null);
    }, ms);
  });
  try {
    return await Promise.race([work, timeout]);
  } catch (error) {
    console.error("[middleware] session check failed; continuing as signed out:", error);
    return null;
  } finally {
    clearTimeout(timer);
  }
}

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
  if (pathname === HEALTH_PATH) return proceed();

  const url = normalizeSupabaseUrl(process.env.SUPABASE_URL) ?? normalizeSupabaseUrl(process.env.NEXT_PUBLIC_SUPABASE_URL);
  const anon = process.env.NEXT_PUBLIC_SUPABASE_ANON_KEY?.trim();
  // Not configured (fresh clone): let the app render; the UI surfaces the config error.
  if (!url || !anon) return proceed();

  const supabase = createServerClient(url, anon, {
    cookieOptions: SESSION_COOKIE_OPTIONS,
    cookies: {
      getAll: () => request.cookies.getAll(),
      setAll: (list, headers) => {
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
  // On a timeout pages go to /login (never treated as signed in) and /api/* passes through to requireUser().
  // The session cookies are left alone, so the user is back in as soon as Supabase answers.
  const result = await withinTimeout(supabase.auth.getUser(), SESSION_TIMEOUT_MS);
  const user = result?.data.user ?? null;

  const isApi = pathname.startsWith("/api/");
  const isPublic = PUBLIC_PREFIXES.some((p) => pathname === p || pathname.startsWith(p));

  if (!user && !isApi && !isPublic) return redirectTo("/login");
  if (user && pathname === "/login" && !user.is_anonymous) return redirectTo("/");

  return proceed();
}

export const config = {
  matcher: ["/((?!_next/static|_next/image|favicon.svg|icon.svg|.*\\.(?:svg|png|jpg|jpeg|gif|webp|ico)$).*)"],
};
