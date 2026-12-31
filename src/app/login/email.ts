import type { SupabaseClient } from "@supabase/supabase-js";

const NO_ANSWER = "The sign-in service did not answer. Please check your connection and try again in a moment.";

type Result = { error: { message: string } | null };

/**
 * A timeout or network failure reaches us as status 0 with the browser's own text ("signal timed out"), and
 * a 5xx carries the server's. Neither helps the user. A 4xx is the auth server answering (wrong password,
 * already registered, rate limit) and its message is worth showing.
 */
function readable({ error }: { error: { message: string; status?: number } | null }): Result {
  if (!error) return { error: null };
  return { error: { message: error.status && error.status < 500 ? error.message : NO_ANSWER } };
}

export async function signInWithEmail(supabase: SupabaseClient, credentials: { email: string; password: string }) {
  return readable(await supabase.auth.signInWithPassword(credentials));
}

/** `signedIn` is false when the project asks new users to confirm their email first: no session yet. */
export async function signUpWithEmail(
  supabase: SupabaseClient,
  { email, password, redirectTo }: { email: string; password: string; redirectTo: string }
): Promise<Result & { signedIn: boolean }> {
  const result = await supabase.auth.signUp({ email, password, options: { emailRedirectTo: redirectTo } });
  return { ...readable(result), signedIn: !result.error && result.data.session !== null };
}
