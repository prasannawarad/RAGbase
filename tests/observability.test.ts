import { describe, expect, it, vi } from "vitest";
import { tapTextStream, type StreamEnd } from "@/lib/observability";

const enc = new TextEncoder();

function source(chunks: string[], opts: { failWith?: Error; hang?: boolean; onCancel?: () => void } = {}) {
  let i = 0;
  return new ReadableStream<Uint8Array>({
    pull(c) {
      if (i < chunks.length) return c.enqueue(enc.encode(chunks[i++]!));
      if (opts.failWith) return c.error(opts.failWith);
      if (opts.hang) return new Promise<void>(() => {});
      c.close();
    },
    cancel: opts.onCancel,
  });
}

describe("tapTextStream", () => {
  it("forwards bytes and reports completion before the stream closes", async () => {
    const ends: StreamEnd[] = [];
    const out = tapTextStream(source(["he", "llo"]), (e) => void ends.push(e));
    expect(await new Response(out).text()).toBe("hello");
    expect(ends).toEqual([{ text: "hello", outcome: "completed", bytes: 5 }]);
  });

  it("reports a mid-stream error with the partial text, and still errors the reader", async () => {
    const ends: StreamEnd[] = [];
    const boom = new Error("upstream died");
    const out = tapTextStream(source(["par"], { failWith: boom }), (e) => void ends.push(e));
    await expect(new Response(out).text()).rejects.toThrow("upstream stream failed");
    expect(ends).toHaveLength(1);
    expect(ends[0]).toMatchObject({ outcome: "error", text: "par", error: boom });
  });

  it("reports a client abort once and cancels the source", async () => {
    const onCancel = vi.fn();
    const onEnd = vi.fn();
    const reader = tapTextStream(source(["a"], { hang: true, onCancel }), onEnd).getReader();
    await reader.read();
    await reader.cancel("client went away");
    await new Promise((r) => setTimeout(r, 0));
    expect(onCancel).toHaveBeenCalled();
    expect(onEnd).toHaveBeenCalledTimes(1);
    expect(onEnd.mock.calls[0]![0]).toMatchObject({ outcome: "aborted", text: "a" });
  });

  it("a throwing callback never breaks the response", async () => {
    vi.spyOn(console, "warn").mockImplementation(() => {});
    const out = tapTextStream(source(["ok"]), () => {
      throw new Error("tracing broke");
    });
    expect(await new Response(out).text()).toBe("ok");
    vi.restoreAllMocks();
  });
});

describe("tapTextStream with a disconnect signal", () => {
  // Next can drop a response without ever reading or cancelling it (client gone before headers).
  it.each([["before", true], ["after", false]])("reports an abort %s the stream is created, unread", async (_n, early) => {
    const abort = new AbortController();
    const onCancel = vi.fn();
    const onEnd = vi.fn();
    if (early) abort.abort();
    tapTextStream(source(["a"], { hang: true, onCancel }), onEnd, abort.signal);
    if (!early) abort.abort();
    await new Promise((r) => setTimeout(r, 0));
    expect(onEnd).toHaveBeenCalledTimes(1);
    expect(onEnd.mock.calls[0]![0]).toMatchObject({ outcome: "aborted" });
    expect(onCancel).toHaveBeenCalled();
  });

  it("ignores a signal that fires after completion", async () => {
    const abort = new AbortController();
    const onEnd = vi.fn();
    await new Response(tapTextStream(source(["a"]), onEnd, abort.signal)).text();
    abort.abort();
    expect(onEnd).toHaveBeenCalledTimes(1);
    expect(onEnd.mock.calls[0]![0]).toMatchObject({ outcome: "completed" });
  });
});
