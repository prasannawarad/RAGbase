import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const create = vi.hoisted(() => vi.fn());
vi.mock("groq-sdk", () => ({
  default: class {
    chat = { completions: { create } };
  },
}));

import { reportError } from "@/lib/errorReporting";
import { embedTexts, generateText as gemini, openGeminiChatTextStream } from "@/lib/gemini";
import { generateText as groq, openGroqChatTextStream } from "@/lib/groq";
import { logger } from "@/lib/logger";
import { tapTextStream } from "@/lib/observability";

// Unquoted and not JSON-shaped: no text heuristic can catch this.
const ECHO = "generation failed for: PRIVATE SENTENCE about merger";
const sdkError = () =>
  Object.assign(new Error(ECHO), {
    status: 400,
    error: { error: { message: ECHO, type: "invalid_request_error", code: "context_length_exceeded", failed_generation: ECHO } },
    cause: new Error(ECHO),
  });

let lines: string[] = [];
let sentry: string[] = [];

beforeEach(() => {
  lines = [];
  sentry = [];
  for (const k of ["log", "warn", "error"] as const) {
    vi.spyOn(console, k).mockImplementation((...a: unknown[]) => void lines.push(a.map(String).join(" ")));
  }
  vi.stubEnv("NODE_ENV", "production");
  vi.stubEnv("GROQ_API_KEY", "gsk_test");
  vi.stubEnv("GEMINI_API_KEY", "gem_test");
  vi.stubEnv("SENTRY_DSN", "https://abc@o1.ingest.sentry.io/42");
});
afterEach(() => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
  vi.restoreAllMocks();
});

/** Sentry goes to the recorder; everything else is the provider. */
function stubFetch(provider: () => Response | Promise<Response>) {
  vi.stubGlobal("fetch", vi.fn(async (url: string, init: RequestInit) => {
    if (String(url).includes("sentry")) {
      sentry.push(String(init.body));
      return new Response("{}");
    }
    return provider();
  }));
}

const PROMPT = { system: "s", user: "p" };

async function record(promise: Promise<unknown>) {
  const error = await promise.then(() => { throw new Error("expected a rejection"); }, (e: unknown) => e);
  logger.warn("provider failed", { err: error });
  await reportError("provider failed", new Error("wrapped", { cause: error }));
  await reportError("provider failed", error);
  const all = [...lines, ...sentry].join("\n");
  expect(all).not.toContain("PRIVATE");
  return JSON.parse(lines[0]!).err as Record<string, unknown>;
}

describe("provider errors carry only allowlisted fields", () => {
  it("groq request", async () => {
    stubFetch(() => new Response("{}"));
    create.mockRejectedValue(sdkError());
    const err = await record(groq(PROMPT));
    expect(err).toEqual({
      name: "Error", message: "provider request failed", provider: "groq", model: expect.any(String),
      status: 400, code: "context_length_exceeded", type: "invalid_request_error",
    });
  });

  it("groq stream open and mid-stream", async () => {
    stubFetch(() => new Response("{}"));
    create.mockRejectedValueOnce(sdkError());
    await record(openGroqChatTextStream(PROMPT));
    lines = [];
    create.mockResolvedValue({
      controller: new AbortController(),
      async *[Symbol.asyncIterator]() {
        yield { choices: [{ delta: { content: "a" } }] };
        throw sdkError();
      },
    });
    const err = await record(new Response(await openGroqChatTextStream(PROMPT)).text());
    expect(err).toMatchObject({ provider: "groq", status: 400 });
  });

  it.each([
    ["embed", () => embedTexts(["t"])],
    ["generate", () => gemini(PROMPT)],
    ["stream", () => openGeminiChatTextStream(PROMPT)],
  ])("gemini %s", async (_n, call) => {
    stubFetch(() => new Response(JSON.stringify({ error: { message: ECHO, status: "INVALID_ARGUMENT" } }), { status: 400 }));
    const err = await record(call());
    expect(err).toMatchObject({ provider: "gemini", status: 400, code: "INVALID_ARGUMENT" });
    expect(err.stack).toBeUndefined();
  });

  it("gemini network failure and mid-stream failure", async () => {
    stubFetch(() => Promise.reject(new TypeError(ECHO)));
    expect(await record(gemini(PROMPT))).toMatchObject({ provider: "gemini", name: "TypeError" });
    lines = [];
    stubFetch(() => new Response(new ReadableStream({ pull: (c) => c.error(new Error(ECHO)) })));
    expect(await record(new Response(await openGeminiChatTextStream(PROMPT)).text())).toMatchObject({ provider: "gemini" });
  });

  it("the stream boundary never hands the raw error to the framework", async () => {
    const out = tapTextStream(new ReadableStream({ pull: (c) => c.error(new Error(ECHO)) }), () => {});
    const thrown = await new Response(out).text().catch((e: unknown) => e as Error);
    expect(thrown).toBeInstanceOf(Error);
    expect(String((thrown as Error).message)).toBe("upstream stream failed");
    expect((thrown as Error).cause).toBeUndefined();
  });
});

describe("groq stream cancel (M4)", () => {
  it("aborts the upstream request even while no tokens are arriving", async () => {
    const controller = new AbortController();
    create.mockResolvedValue({
      controller,
      async *[Symbol.asyncIterator]() {
        yield { choices: [{ delta: { content: "a" } }] };
        await new Promise<void>((r) => controller.signal.addEventListener("abort", () => r()));
      },
    });
    const reader = (await openGroqChatTextStream(PROMPT)).getReader();
    await reader.read();
    await reader.cancel();
    expect(controller.signal.aborted).toBe(true);
  });
});
