import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { __resetGuardForTests, guardRequest } from "@/lib/apiGuard";

async function status(headers: Record<string, string>) {
  const req = new Request("https://app.example/api/x", { method: "POST", headers });
  return (await guardRequest(req, { name: "origin", limit: 100 }))?.status ?? 200;
}

beforeEach(() => {
  __resetGuardForTests();
  vi.stubEnv("NODE_ENV", "production");
  vi.stubEnv("VERCEL_URL", "ragbase-abc.vercel.app");
  vi.stubEnv("VERCEL_PROJECT_PRODUCTION_URL", "");
  vi.stubEnv("VERCEL_BRANCH_URL", "ragbase-git-feat-x.vercel.app");
  vi.stubEnv("ALLOWED_ORIGINS", "https://app.example/, bare.example, http://box.local:3000");
});
afterEach(() => vi.unstubAllEnvs());

describe("guardRequest: exact origin match", () => {
  it.each([
    "https://app.example",
    "https://bare.example",
    "http://box.local:3000",
    "https://ragbase-abc.vercel.app",
    "https://ragbase-git-feat-x.vercel.app", // the branch address a preview is shared under
  ])("allows %s", async (origin) => {
    expect(await status({ origin })).toBe(200);
  });

  it.each([
    "https://ragbase-git-other.vercel.app", // another branch
    "http://ragbase-git-feat-x.vercel.app",
    "http://app.example", // scheme
    "https://app.example:8443", // port
    "https://sub.app.example", // subdomain
    "https://app.example.evil.test", // prefix
    "https://evilapp.example", // suffix
    "http://box.local",
    "http://localhost:3000", // dev only
    "null", // sandboxed iframe
    "*",
    "https://evil@app.example", // parses to an allowed origin, but no browser sends it
    "blob:https://app.example/x",
    "https://app.example\\.evil.test",
    "https://app.example/",
    "HTTPS://APP.EXAMPLE",
  ])("rejects %s", async (origin) => {
    expect(await status({ origin })).toBe(403);
  });

  it("falls back to the Referer's origin when there is no Origin", async () => {
    expect(await status({ referer: "https://app.example/some/page" })).toBe(200);
    expect(await status({ referer: "https://evil.test/https://app.example" })).toBe(403);
    expect(await status({ referer: "https://evil@app.example/x" })).toBe(403);
    expect(await status({ referer: "blob:https://app.example/x" })).toBe(403);
    expect(await status({ referer: "https://app.example\\.evil.test/" })).toBe(403);
    expect(await status({ referer: "garbage" })).toBe(403);
  });

  it.each(["*", "null", "data:text/html,x", "file:///tmp/x", ","])(
    "ALLOWED_ORIGINS=%s allows no foreign or opaque origin",
    async (value) => {
      vi.stubEnv("ALLOWED_ORIGINS", value);
      expect(await status({ origin: "https://evil.test" })).toBe(403);
      expect(await status({ origin: "null" })).toBe(403);
    }
  );

  it("does not treat a localhost look-alike as local in development", async () => {
    vi.stubEnv("NODE_ENV", "development");
    expect(await status({ origin: "http://localhost:4000" })).toBe(200);
    expect(await status({ origin: "http://localhost.evil.test" })).toBe(403);
  });
});
