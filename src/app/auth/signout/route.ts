import { cookies } from "next/headers";
import { redirectWithin } from "@/app/auth/redirect";
import { checkOrigin } from "@/lib/apiGuard";
import { logger } from "@/lib/logger";
import { withAuthTimeout } from "@/lib/security/authTimeout";
import { isAuthCookie, SESSION_COOKIE_OPTIONS } from "@/lib/security/cookies";
import { createRequestClient } from "@/lib/supabase/request";

const REVOKE_TIMEOUT_MS = 2_000;

/**
 * POST-only and same-origin, so another site cannot log the user out (CSRF).
 *
 * `Sec-Fetch-Site: same-origin` is the browser's own word that our page sent the form, and a page cannot
 * forge it. It is accepted besides ALLOWED_ORIGINS so that an address missing from that list cannot leave
 * someone unable to sign out.
 *
 * Revoking the session at Supabase is best effort; removing it from this browser is not. If the auth
 * server does not answer, the user must still be signed out of the computer in front of them.
 */
export async function POST(request: Request) {
  const foreign = checkOrigin(request);
  if (foreign && request.headers.get("sec-fetch-site") !== "same-origin") return foreign;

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
