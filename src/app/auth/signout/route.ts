import { cookies } from "next/headers";
import { redirectWithin } from "@/app/auth/redirect";
import { logger } from "@/lib/logger";
import { withAuthTimeout } from "@/lib/security/authTimeout";
import { isAuthCookie, SESSION_COOKIE_OPTIONS } from "@/lib/security/cookies";
import { createRequestClient } from "@/lib/supabase/request";

const REVOKE_TIMEOUT_MS = 2_000;

/**
 * POST-only so a link or <img> on another site cannot log the user out (CSRF).
 *
 * Revoking the session at Supabase is best effort; removing it from this browser is not. If the auth
 * server does not answer, the user must still be signed out of the computer in front of them.
 */
export async function POST() {
  try {
    const supabase = await createRequestClient();
    const { error } = await withAuthTimeout(supabase.auth.signOut(), REVOKE_TIMEOUT_MS);
    if (error) throw error;
  } catch (err) {
    logger.warn("sign-out: session not revoked at the auth server", { err });
  }
  // Read after signOut(): a refresh during it can store the session under new chunk names.
  const store = await cookies();
  for (const { name } of store.getAll()) {
    if (isAuthCookie(name)) store.set(name, "", { ...SESSION_COOKIE_OPTIONS, maxAge: 0 });
  }
  // 303 turns the POST into a GET on /login.
  return redirectWithin("/login", 303);
}
