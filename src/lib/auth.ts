import "server-only";

import { NextResponse } from "next/server";
import { createClient, type AuthError, type SupabaseClient, type User } from "@supabase/supabase-js";
import { apiError } from "@/lib/api/http";
import { withAuthTimeout } from "@/lib/security/authTimeout";
import { getSupabaseAnonKey, getSupabaseProjectUrl, isSupabaseAuthConfigured } from "@/lib/supabase/env";
import { createRequestClient } from "@/lib/supabase/request";

export type AuthContext = {
  /** Supabase client scoped to this user — all queries run under RLS. */
  supabase: SupabaseClient;
  user: User;
};

export type AuthResult = ({ ok: true } & AuthContext) | { ok: false; response: NextResponse };

function bearerToken(req: Request): string | null {
  const header = req.headers.get("authorization");
  const match = header?.match(/^Bearer\s+(.+)$/i);
  return match ? match[1]!.trim() : null;
}

/**
 * True when the auth server looked at the credentials and refused them (or there were none). Anything else
 * (network failure, 5xx, 429, unreadable reply) says nothing about the user, so it must not read as "signed out".
 */
function isRejection(error: AuthError): boolean {
  const { status } = error;
  return status !== undefined && status >= 400 && status < 500 && status !== 429;
}

function authUnavailable(cause: unknown): AuthResult {
  console.error("[auth] could not verify the session:", cause);
  const body = { error: "Sign-in service is not responding. Please try again.", code: "unavailable" };
  return { ok: false, response: NextResponse.json(body, { status: 503, headers: { "Retry-After": "5" } }) };
}

/**
 * Authenticate an API request. Call near the top of every data route:
 *
 *   const auth = await requireUser(req);
 *   if (!auth.ok) return auth.response;
 *   const { supabase, user } = auth;
 *
 * Two credential sources, same result (a client acting as the user, under RLS):
 *   1. Session cookie — the browser app.
 *   2. `Authorization: Bearer <access_token>` — CLI tools such as `npm run eval`.
 *
 * Uses auth.getUser(), which validates the JWT with the Supabase Auth server (unlike
 * getSession(), which only trusts the cookie). Returns 401 when there is no valid session, 503
 * `not_configured` when Supabase is not set up, and 503 `unavailable` when the auth server fails or
 * takes longer than AUTH_TIMEOUT_MS.
 */
export async function requireUser(req: Request): Promise<AuthResult> {
  if (!isSupabaseAuthConfigured()) {
    return { ok: false, response: apiError(503, "not_configured", "Supabase is not configured") };
  }

  const token = bearerToken(req);
  const supabase = token
    ? createClient(getSupabaseProjectUrl()!, getSupabaseAnonKey()!, {
        global: { headers: { Authorization: `Bearer ${token}` } },
        auth: { persistSession: false, autoRefreshToken: false },
      })
    : await createRequestClient();

  let result: Awaited<ReturnType<typeof supabase.auth.getUser>>;
  try {
    result = await withAuthTimeout(token ? supabase.auth.getUser(token) : supabase.auth.getUser());
  } catch (e) {
    return authUnavailable(e);
  }
  const { data, error } = result;
  if (error && !isRejection(error)) return authUnavailable(error);
  if (error || !data.user) {
    return { ok: false, response: apiError(401, "unauthorized", "Authentication required") };
  }
  return { ok: true, supabase, user: data.user };
}
