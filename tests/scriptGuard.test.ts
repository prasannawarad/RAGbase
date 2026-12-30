import { describe, expect, it } from "vitest";
import { isLocalUrl, remoteTargets } from "../scripts/lib/localGuard";

describe("isLocalUrl", () => {
  it.each([
    "http://localhost:3000",
    "http://127.0.0.1:54321",
    "http://[::1]:3000",
    "https://LOCALHOST",
    "http://localhost:54321/rest/v1/",
  ])("accepts %s", (url) => expect(isLocalUrl(url)).toBe(true));

  it.each([
    "https://abcd.supabase.co",
    "https://ragbase.vercel.app",
    "http://localhost.evil.com",
    "http://127.0.0.1.nip.io",
    "http://localhost@evil.com",
    "http://localhost:3000@evil.com",
    "http://192.168.1.10:3000",
    "localhost:3000",
    "ftp://localhost",
    "",
    "not a url",
  ])("rejects %s", (url) => expect(isLocalUrl(url)).toBe(false));
});

describe("remoteTargets", () => {
  it("names every target that is not local", () => {
    expect(remoteTargets({ app: "http://localhost:3000", supabase: "http://127.0.0.1:54321" })).toEqual([]);
    expect(remoteTargets({ app: "http://localhost:3000", supabase: "https://abcd.supabase.co" })).toEqual([
      "supabase (https://abcd.supabase.co)",
    ]);
  });
});
