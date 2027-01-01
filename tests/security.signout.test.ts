import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const m = vi.hoisted(() => ({ jar: new Map<string, string>(), signOut: vi.fn(async () => ({ error: null })) }));
vi.mock("next/headers", () => ({
  cookies: async () => ({
    getAll: () => [...m.jar].map(([name, value]) => ({ name, value })),
    set: (name: string) => m.jar.delete(name),
  }),
}));
vi.mock("@/lib/supabase/request", () => ({ createRequestClient: async () => ({ auth: { signOut: m.signOut } }) }));

import { POST } from "@/app/auth/signout/route";

const signout = (headers: Record<string, string>) =>
  POST(new Request("http://0.0.0.0:3000/auth/signout", { method: "POST", headers }));

beforeEach(() => {
  m.jar.clear();
  m.jar.set("sb-ref-auth-token", "session");
  m.signOut.mockClear();
  vi.stubEnv("NODE_ENV", "production");
  vi.stubEnv("ALLOWED_ORIGINS", "https://app.example");
});
afterEach(() => vi.unstubAllEnvs());

describe("sign-out origin check", () => {
  it.each<[string, Record<string, string>]>([
    ["foreign site", { origin: "https://evil.example", "sec-fetch-site": "cross-site" }],
    ["sibling subdomain", { origin: "https://other.app.example", "sec-fetch-site": "same-site" }],
    ["foreign, browser without Sec-Fetch-Site", { origin: "https://evil.example" }],
    ["sandboxed page", { origin: "null", "sec-fetch-site": "cross-site" }],
    ["foreign Referer only", { referer: "https://evil.example/x" }],
  ])("refuses and changes nothing: %s", async (_name, headers) => {
    const res = await signout(headers);
    expect(res.status).toBe(403);
    expect(await res.json()).toMatchObject({ code: "forbidden", error: expect.any(String) });
    expect(m.signOut).not.toHaveBeenCalled();
    expect(m.jar.size).toBe(1);
  });

  it.each<[string, Record<string, string>]>([
    ["listed origin", { origin: "https://app.example" }],
    // An address missing from ALLOWED_ORIGINS must not trap the user in their session.
    ["unlisted address, but the app's own page", { origin: "http://127.0.0.1:3000", "sec-fetch-site": "same-origin" }],
    ["no browser headers (curl)", {}],
  ])("signs out: %s", async (_name, headers) => {
    const res = await signout(headers);
    expect(res.status).toBe(303);
    expect(m.signOut).toHaveBeenCalledOnce();
    expect(m.jar.size).toBe(0);
  });
});
