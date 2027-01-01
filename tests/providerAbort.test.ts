import { createServer, type Server } from "node:http";
import type { AddressInfo } from "node:net";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

/** The real SDK and the real fetch, against a local server: does a departed client stop costing requests? */
let server: Server;
let hits = 0;
let closed = 0;
let respond: "503" | "hang" = "503";
const PROMPT = { system: "s", user: "u" };

beforeEach(async () => {
  hits = closed = 0;
  server = createServer((req, res) => {
    hits++;
    res.on("close", () => void (res.writableFinished || closed++));
    req.resume();
    if (respond === "503") res.writeHead(503, { "retry-after-ms": "150" }).end("{}");
  });
  await new Promise<void>((r) => server.listen(0, "127.0.0.1", r));
  const base = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
  vi.resetModules();
  vi.stubEnv("GROQ_API_KEY", "k");
  vi.stubEnv("GEMINI_API_KEY", "k");
  vi.stubEnv("GROQ_BASE_URL", base);
  const real = globalThis.fetch;
  vi.stubGlobal("fetch", (url: string | URL | Request, init?: RequestInit) =>
    real(typeof url === "string" ? url.replace("https://generativelanguage.googleapis.com", base) : url, init));
});
afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
  server.closeAllConnections();
  server.close();
});

const wait = (ms: number) => new Promise((r) => setTimeout(r, ms));

describe("abort signal reaches the providers", () => {
  it.each(["generateText", "openGroqChatTextStream"] as const)("M12: groq %s does not retry a 503 for a client that left", async (name) => {
    respond = "503";
    const groq = await import("@/lib/groq");
    const client = new AbortController();
    const call = groq[name](PROMPT, { signal: client.signal }).catch((e: unknown) => e);
    while (!hits) await wait(5);
    client.abort();
    expect(await call).toBeInstanceOf(Error);
    await wait(400);
    expect(hits).toBe(1);
  });

  it("still retries for a client that stays", async () => {
    respond = "503";
    const { generateText } = await import("@/lib/groq");
    await expect(generateText(PROMPT, { signal: new AbortController().signal })).rejects.toThrow();
    expect(hits).toBeGreaterThan(1);
  });

  it.each([
    ["@/lib/groq", "generateText"], ["@/lib/groq", "openGroqChatTextStream"],
    ["@/lib/gemini", "generateText"], ["@/lib/gemini", "openGeminiChatTextStream"],
  ])("%s %s closes a request that is still waiting", async (path, name) => {
    respond = "hang";
    const provider = (path === "@/lib/groq" ? await import("@/lib/groq") : await import("@/lib/gemini")) as unknown as Record<string, (p: object, o: object) => Promise<unknown>>;
    const client = new AbortController();
    const call = provider[name]!(PROMPT, { signal: client.signal }).catch((e: unknown) => e);
    while (!hits) await wait(5);
    client.abort();
    expect(await call).toBeInstanceOf(Error);
    await wait(50);
    expect([hits, closed]).toEqual([1, 1]);
  });
});
