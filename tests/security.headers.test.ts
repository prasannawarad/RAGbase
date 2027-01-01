import { createRequire } from "node:module";
import { afterEach, describe, expect, it, vi } from "vitest";

const require = createRequire(import.meta.url);

async function headersFor(nodeEnv: string) {
  vi.stubEnv("NODE_ENV", nodeEnv);
  const path = require.resolve("../next.config.js");
  delete require.cache[path];
  const [rule] = await require(path).headers();
  const headers = Object.fromEntries(rule.headers.map((h: { key: string; value: string }) => [h.key, h.value]));
  return { source: rule.source as string, headers: headers as Record<string, string> };
}

afterEach(() => vi.unstubAllEnvs());

describe("static security headers (next.config.js)", () => {
  it("apply to every path", async () => {
    const { source, headers } = await headersFor("production");
    expect(source).toBe("/:path*");
    expect(headers).toMatchObject({
      "X-Content-Type-Options": "nosniff",
      "X-Frame-Options": "DENY",
      "Referrer-Policy": "strict-origin-when-cross-origin",
      "Strict-Transport-Security": "max-age=63072000",
    });
    expect(headers["Permissions-Policy"]).toContain("camera=()");
  });

  it("send HSTS in production only", async () => {
    expect((await headersFor("development")).headers).not.toHaveProperty("Strict-Transport-Security");
  });
});
