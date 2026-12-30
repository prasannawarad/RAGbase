/**
 * The CLI scripts run as real processes, pointed at hosts that must be refused before any request is
 * made (".invalid" never resolves, so a broken guard fails here without reaching anything).
 */
import { spawnSync } from "node:child_process";
import path from "node:path";
import { describe, expect, it } from "vitest";
import { argValue } from "../scripts/lib/args";

describe("argValue", () => {
  it("reads both --name value and --name=value", () => {
    expect(argValue("base", "d", ["--base", "http://a"])).toBe("http://a");
    expect(argValue("base", "d", ["--base=http://a?x=1"])).toBe("http://a?x=1");
    expect(argValue("base", "d", ["--other=1"])).toBe("d");
  });

  it("throws rather than silently using the default when the value is missing", () => {
    for (const argv of [["--base"], ["--base="], ["--base", "--reset"]]) {
      expect(() => argValue("base", "d", argv), argv.join(" ")).toThrow("--base needs a value");
    }
  });
});

const ROOT = path.join(__dirname, "..");

function run(script: string, args: string[], env: Record<string, string>) {
  const res = spawnSync(path.join(ROOT, "node_modules", ".bin", "tsx"), [path.join("scripts", script), ...args], {
    cwd: ROOT,
    encoding: "utf8",
    timeout: 30_000,
    // Explicit variables win over any .env.local on the machine running the tests.
    env: { PATH: process.env.PATH, NODE_ENV: "test", ...env },
  });
  return { status: res.status, output: `${res.stdout}${res.stderr}` };
}

const hosted = {
  SUPABASE_URL: "https://project.example.invalid",
  NEXT_PUBLIC_SUPABASE_ANON_KEY: "anon",
  SUPABASE_SERVICE_ROLE_KEY: "service",
  GEMINI_API_KEY: "gemini",
  EVAL_EMAIL: "eval@example.invalid",
  EVAL_PASSWORD: "password",
};

describe("scripts refuse non-local targets", { timeout: 60_000 }, () => {
  it.each([[["--dry"]], [[]]])("reembed %j stops at a hosted project and names it", (args) => {
    const { status, output } = run("reembed.ts", args, hosted);
    expect(status).toBe(1);
    expect(output).toContain("Target: https://project.example.invalid");
    expect(output).toContain("Refusing");
    expect(output).toContain("--allow-remote");
  });

  it("reembed goes past the guard with --allow-remote", () => {
    const { output } = run("reembed.ts", ["--dry", "--allow-remote"], hosted);
    expect(output).toContain("Target: https://project.example.invalid");
    expect(output).not.toContain("Refusing");
  });

  it("eval:seed honours --base=URL, so a remote one is refused", () => {
    const env = { ...hosted, SUPABASE_URL: "http://127.0.0.1:1" };
    const { status, output } = run("seed-eval.ts", ["--base=https://app.example.invalid"], env);
    expect(status).toBe(1);
    expect(output).toContain("app (https://app.example.invalid)");
  });
});
