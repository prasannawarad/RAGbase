import { describe, expect, it } from "vitest";
import { buildCsp, createNonce, PDFJS_SCRIPTS } from "@/lib/security/csp";

function directives(csp: string): Record<string, string[]> {
  return Object.fromEntries(
    csp.split("; ").map((d) => {
      const [name, ...sources] = d.split(" ");
      return [name, sources];
    })
  );
}

const SUPABASE = "https://ref.supabase.co";

describe("buildCsp", () => {
  const prod = directives(buildCsp({ nonce: "abc", supabaseUrl: SUPABASE }));

  it("allows only own, nonced and pinned pdf.js scripts in production", () => {
    expect(prod["script-src"]).toEqual(["'self'", "'nonce-abc'", ...PDFJS_SCRIPTS]);
  });

  it("pins pdf.js to exact files, not the whole CDN", () => {
    for (const src of PDFJS_SCRIPTS) expect(src).toMatch(/\/pdf\.js\/3\.11\.174\/pdf(\.worker)?\.min\.js$/);
  });

  it("allows blob: for workers but never for scripts", () => {
    expect(prod["worker-src"]).toContain("blob:");
    expect(prod["script-src"]).not.toContain("blob:");
  });

  it("allows the Supabase origin over https and wss, dropping any path", () => {
    const csp = directives(buildCsp({ nonce: "n", supabaseUrl: `${SUPABASE}/rest/v1/` }));
    expect(csp["connect-src"]).toEqual(["'self'", SUPABASE, "wss://ref.supabase.co"]);
  });

  it("supports a local Supabase over http/ws", () => {
    const csp = directives(buildCsp({ nonce: "n", supabaseUrl: "http://127.0.0.1:54321" }));
    expect(csp["connect-src"]).toEqual(["'self'", "http://127.0.0.1:54321", "ws://127.0.0.1:54321"]);
  });

  it.each([undefined, "", "not a url", "javascript:alert(1)", "x; script-src *", "https://a.co;sandbox", "https://a.co,b", "https://*", "https://*.co"])(
    "adds nothing for an unusable Supabase URL (%s)",
    (supabaseUrl) => {
      const csp = directives(buildCsp({ nonce: "n", supabaseUrl }));
      expect(csp["connect-src"]).toEqual(["'self'"]);
      expect(csp["script-src"]).not.toContain("*");
      expect(csp).not.toHaveProperty("sandbox");
    }
  );

  it("denies framing, plugins and <base>", () => {
    expect(prod["frame-ancestors"]).toEqual(["'none'"]);
    expect(prod["object-src"]).toEqual(["'none'"]);
    expect(prod["base-uri"]).toEqual(["'none'"]);
  });

  it("relaxes only eval and ws: in development", () => {
    const dev = directives(buildCsp({ nonce: "abc", supabaseUrl: SUPABASE, isDev: true }));
    expect(dev["script-src"]).toEqual([...prod["script-src"]!, "'unsafe-eval'"]);
    expect(dev["connect-src"]).toEqual([...prod["connect-src"]!, "ws:"]);
    expect(dev["script-src"]).not.toContain("'unsafe-inline'");
  });
});

describe("createNonce", () => {
  it("is 128 bits of base64 and different every time", () => {
    const nonces = Array.from({ length: 100 }, createNonce);
    for (const n of nonces) expect(n).toMatch(/^[A-Za-z0-9+/]{22}==$/);
    expect(new Set(nonces).size).toBe(100);
  });
});
