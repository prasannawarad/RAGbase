import { redirectWithin } from "@/app/auth/redirect";
import { logger } from "@/lib/logger";
import { withAuthTimeout } from "@/lib/security/authTimeout";
import { createRequestClient } from "@/lib/supabase/request";

/**
 * Landing point for email-confirmation / magic links: swaps the ?code for a session cookie.
 * Any other query parameter (such as ?next=) is ignored, so a link cannot redirect elsewhere.
 */
export async function GET(request: Request) {
  const code = new URL(request.url).searchParams.get("code");
  if (code) {
    try {
      const supabase = await createRequestClient();
      const { error } = await withAuthTimeout(supabase.auth.exchangeCodeForSession(code));
      if (error) throw error;
      return redirectWithin("/", 307);
    } catch (err) {
      logger.warn("auth callback: code exchange failed", { err });
    }
  }
  return redirectWithin("/login?error=confirmation_failed", 307);
}
