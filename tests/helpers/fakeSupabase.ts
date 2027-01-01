import http from "node:http";
import type { AddressInfo } from "node:net";

/**
 * A fake Supabase Auth HTTP server for driving the real @supabase/ssr client. The refresh token and the
 * access token each name the behaviour they trigger ("429", "hang", …), so tests can run concurrently.
 */
export type Behaviour = "ok" | "refused" | "429" | "500" | "540" | "html403" | "hang" | "drop";

const b64 = (v: unknown) => Buffer.from(JSON.stringify(v)).toString("base64url");

/** A session whose refresh and user calls behave as told. `pad` makes it large enough to be chunked. */
export function fakeSession(opts: { refresh?: Behaviour; user?: Behaviour; expired?: boolean; pad?: number } = {}) {
  const { refresh = "ok", user = "ok", expired = false, pad = 0 } = opts;
  const exp = Math.floor(Date.now() / 1000) + (expired ? -60 : 3600);
  return {
    access_token: `${b64({ alg: "HS256", typ: "JWT" })}.${b64({ sub: "u1", exp, user })}.c2ln`,
    refresh_token: refresh,
    token_type: "bearer",
    expires_in: 3600,
    expires_at: exp,
    user: { id: "u1", aud: "authenticated", is_anonymous: true, user_metadata: { pad: "x".repeat(pad) } },
  };
}

export async function startFakeSupabase() {
  const calls: string[] = [];
  const signupDelay = { ms: 0 };
  const server = http.createServer((req, res) => {
    let body = "";
    req.on("data", (d) => (body += d));
    req.on("end", () => {
      const url = new URL(req.url!, "http://x");
      const json = (status: number, value: unknown) => {
        res.writeHead(status, { "content-type": "application/json" });
        res.end(JSON.stringify(value));
      };
      const act = (behaviour: Behaviour, ok: () => void) => {
        calls.push(`${req.method} ${url.pathname} ${behaviour}`);
        if (behaviour === "ok") return ok();
        if (behaviour === "refused") {
          const refresh = url.pathname.endsWith("/token");
          return json(refresh ? 400 : 403, { code: refresh ? "refresh_token_not_found" : "bad_jwt", message: "refused" });
        }
        if (behaviour === "html403") {
          res.writeHead(403, { "content-type": "text/html" });
          return res.end("<html>blocked by a proxy</html>");
        }
        if (behaviour === "hang") return;
        if (behaviour === "drop") return req.socket.destroy();
        json(Number(behaviour), { code: "x", message: "try later" });
      };
      const bearer = req.headers.authorization?.split(".")[1];
      const claims = bearer ? JSON.parse(Buffer.from(bearer, "base64url").toString()) : { user: "refused" };

      if (url.pathname === "/auth/v1/token") {
        const pkce = url.searchParams.get("grant_type") === "pkce";
        const { refresh_token, auth_code } = JSON.parse(body);
        const token: Behaviour = pkce ? (auth_code === "good" ? "ok" : "refused") : refresh_token;
        return act(token, () => json(200, fakeSession({ pad: 5000 })));
      }
      if (url.pathname === "/auth/v1/signup") {
        calls.push("POST /auth/v1/signup");
        setTimeout(() => json(200, fakeSession()), signupDelay.ms);
        return;
      }
      if (url.pathname === "/auth/v1/logout") return act(claims.user, () => res.writeHead(204).end());
      return act(claims.user, () => json(200, fakeSession().user));
    });
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  return {
    url: `http://127.0.0.1:${(server.address() as AddressInfo).port}`,
    calls,
    signupDelay,
    close: () => {
      server.closeAllConnections();
      server.close();
    },
  };
}

export const SESSION_COOKIE = "sb-127-auth-token";

/** Cookies as @supabase/ssr stores a session, chunked when it is long. */
export function sessionCookies(session: ReturnType<typeof fakeSession>): Record<string, string> {
  const value = `base64-${b64(session)}`;
  if (value.length <= 3180) return { [SESSION_COOKIE]: value };
  const chunks = value.match(/.{1,3180}/g)!;
  return Object.fromEntries(chunks.map((c, i) => [`${SESSION_COOKIE}.${i}`, c]));
}
