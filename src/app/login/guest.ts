import type { SupabaseClient } from "@supabase/supabase-js";
import { isRefusal } from "@/lib/security/authFailure";
import { withAuthTimeout } from "@/lib/security/authTimeout";

/**
 * "Continue as guest". A guest account has no password: replacing its session makes its documents
 * unreachable. So keep a session that still works, and create a new guest only when there is none or the
 * auth server refused it, never when we could not find out.
 *
 * Creating a guest cannot safely be retried: the server may have made the account and only the answer is
 * late. So after `slowMs` this calls `onSlow` and keeps waiting for the same request; the caller keeps its
 * buttons disabled meanwhile. browserAuthFetch ends the wait at 30 s.
 */
export async function continueAsGuest(
  supabase: SupabaseClient,
  onSlow?: () => void,
  slowMs = 5_000
): Promise<{ error: { message: string } | null }> {
  const unavailable = {
    error: { message: "Sign-in service is not responding. Your data is safe. Please try again in a moment." },
  };
  try {
    const { data, error } = await withAuthTimeout(supabase.auth.getUser());
    if (data.user) return { error: null };
    if (error && !isRefusal(error)) return unavailable;
  } catch {
    return unavailable;
  }
  const slow = setTimeout(() => onSlow?.(), slowMs);
  try {
    const { error } = await supabase.auth.signInAnonymously();
    // Status 0 is a timeout or network failure. A 4xx message (rate limit, guests disabled) is worth showing.
    if (error && !(error.status && error.status < 500)) {
      return { error: { message: "Could not create a guest workspace: the sign-in service did not answer. Please try again." } };
    }
    return { error };
  } finally {
    clearTimeout(slow);
  }
}
