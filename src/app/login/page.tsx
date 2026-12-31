"use client";

import ThemeToggle from "@/components/ThemeToggle";
import { useRef, useState, type FormEvent } from "react";
import { useRouter } from "next/navigation";
import { signInWithEmail, signUpWithEmail } from "@/app/login/email";
import { continueAsGuest } from "@/app/login/guest";
import { getSupabaseBrowser } from "@/lib/supabase/client";

type Mode = "signin" | "signup";

const SLOW_GUEST = "Creating your guest workspace is taking longer than usual. Still trying…";

const field =
  "w-full rounded-xl border border-[var(--border)] bg-[var(--surface)] px-3.5 py-2.5 text-sm text-[var(--text-bright)] outline-none transition focus:border-[var(--focus-ring)]";

export default function LoginPage() {
  const router = useRouter();
  const [mode, setMode] = useState<Mode>("signin");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  // `busy` disables the buttons only after a render; two clicks before that would create two guests.
  const inFlight = useRef(false);

  const enterApp = () => {
    router.replace("/");
    router.refresh();
  };

  async function run<T extends { error: { message: string } | null }>(action: () => Promise<T>, onDone: (result: T) => void = enterApp) {
    if (inFlight.current) return;
    inFlight.current = true;
    setBusy(true);
    setError(null);
    setNotice(null);
    try {
      const result = await action();
      if (result.error) setError(result.error.message);
      else onDone(result);
    } catch (e) {
      setError(e instanceof Error ? e.message : "Something went wrong");
    } finally {
      inFlight.current = false;
      setNotice((n) => (n === SLOW_GUEST ? null : n));
      setBusy(false);
    }
  }

  function onSubmit(e: FormEvent) {
    e.preventDefault();
    const supabase = getSupabaseBrowser();
    if (mode === "signin") {
      void run(() => signInWithEmail(supabase, { email, password }));
    } else {
      void run(
        () => signUpWithEmail(supabase, { email, password, redirectTo: `${window.location.origin}/auth/callback` }),
        ({ signedIn }) => (signedIn ? enterApp() : setNotice("Check your inbox to confirm your email, then sign in."))
      );
    }
  }

  return (
    <main className="relative flex h-full w-full items-center justify-center overflow-y-auto p-4">
      <ThemeToggle className="absolute right-4 top-4" />
      <div
        className="w-full max-w-sm rounded-2xl border border-[var(--border)] p-6 sm:p-8"
        style={{ background: "var(--surface)", boxShadow: "var(--shadow-lg)" }}
      >
        <h1 className="font-display text-3xl font-medium tracking-tight text-[var(--text-bright)]">RAGBase</h1>
        <p className="mt-1 text-sm text-[var(--text)]">
          {mode === "signin" ? "Sign in to your document workspace." : "Create an account to get started."}
        </p>

        <form onSubmit={onSubmit} className="mt-5 space-y-3">
          <label className="block">
            <span className="mb-1 block text-xs text-[var(--text)]">Email</span>
            <input
              type="email"
              required
              autoComplete="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              className={field}
            />
          </label>
          <label className="block">
            <span className="mb-1 block text-xs text-[var(--text)]">Password</span>
            <input
              type="password"
              required
              minLength={8}
              autoComplete={mode === "signin" ? "current-password" : "new-password"}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              className={field}
            />
          </label>

          {error && (
            <p role="alert" className="text-sm" style={{ color: "var(--danger)" }}>
              {error}
            </p>
          )}
          {notice && (
            <p role="status" className="text-sm" style={{ color: "var(--accent)" }}>
              {notice}
            </p>
          )}

          <button
            type="submit"
            disabled={busy}
            className="w-full rounded-xl px-4 py-2.5 text-sm font-semibold transition hover:opacity-90 disabled:opacity-50"
            style={{ background: "var(--btn-bg)", color: "var(--btn-fg)" }}
          >
            {busy ? "Please wait…" : mode === "signin" ? "Sign in" : "Create account"}
          </button>
        </form>

        <button
          type="button"
          onClick={() => {
            setMode(mode === "signin" ? "signup" : "signin");
            setError(null);
            setNotice(null);
          }}
          className="mt-3 w-full text-center text-xs text-[var(--text)] underline-offset-2 hover:underline"
        >
          {mode === "signin" ? "No account? Create one" : "Already have an account? Sign in"}
        </button>

        <div className="my-4 flex items-center gap-3 text-xs text-[var(--text)]">
          <span className="h-px flex-1 bg-[var(--border)]" />
          or
          <span className="h-px flex-1 bg-[var(--border)]" />
        </div>

        <button
          type="button"
          onClick={() => void run(() => continueAsGuest(getSupabaseBrowser(), () => setNotice(SLOW_GUEST)))}
          disabled={busy}
          className="w-full rounded-xl border border-[var(--border)] px-4 py-2.5 text-sm text-[var(--text-bright)] transition hover:bg-[var(--panel-hover)] disabled:opacity-50"
        >
          Continue as guest
        </button>
        <p className="mt-2 text-center text-[11px] text-[var(--text)]">
          Guest data is private to this browser and may be lost if you clear cookies.
        </p>
      </div>
    </main>
  );
}
