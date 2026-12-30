import type { SupabaseClient } from "@supabase/supabase-js";
import { isRefusal } from "@/lib/security/authFailure";
import { withAuthTimeout } from "@/lib/security/authTimeout";

/**
 * "Continue as guest". A guest account has no password: replacing its session makes its documents
 * unreachable. So keep a session that still works, and create a new guest only when there is none or the
 * auth server refused it, never when we could not find out.
 */
export async function continueAsGuest(supabase: SupabaseClient): Promise<{ error: { message: string } | null }> {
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
  return supabase.auth.signInAnonymously();
}
