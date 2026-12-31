import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { createProgressPoller, isStopped, queueDocument, RateLimitedError } from "@/lib/client/ingest";

const stored = { document: { id: "d1", status: "queued" }, duplicate: false };
const reply = (status: number, body: unknown, retryAfter?: string) =>
  new Response(JSON.stringify(body), { status, headers: retryAfter === undefined ? {} : { "Retry-After": retryAfter } });
const limited = (retryAfter?: string) => reply(429, { error: "Too many requests.", code: "rate_limited" }, retryAfter);
const payload = { documentName: "a.txt", chunks: ["x"] };

let fetchMock: ReturnType<typeof vi.fn>;
beforeEach(() => {
  vi.useFakeTimers();
  fetchMock = vi.fn();
  vi.stubGlobal("fetch", fetchMock);
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

describe("queueDocument at the upload limit", () => {
  it("waits for a short Retry-After, counting down, and then stores the file", async () => {
    fetchMock.mockResolvedValueOnce(limited("3")).mockResolvedValueOnce(reply(202, stored));
    const waits: number[] = [];
    const result = queueDocument(payload, { onWait: (s) => waits.push(s) });
    await vi.advanceTimersByTimeAsync(2900);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(200);
    expect(await result).toEqual(stored);
    expect(waits).toEqual([3, 2, 1]);
  });

  it("waits 5 seconds when the server names no time", async () => {
    fetchMock.mockResolvedValueOnce(limited()).mockResolvedValueOnce(reply(202, stored));
    const result = queueDocument(payload);
    await vi.advanceTimersByTimeAsync(4900);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(200);
    expect(await result).toEqual(stored);
  });

  it("does not wait for a long Retry-After", async () => {
    fetchMock.mockResolvedValue(limited("7200"));
    const error = await queueDocument(payload).catch((e) => e);
    expect(error).toBeInstanceOf(RateLimitedError);
    expect(error.message).toBe("Upload limit reached. Try again in about 2 hours.");
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("gives up if short waits never help", async () => {
    fetchMock.mockImplementation(async () => limited("60"));
    const error = queueDocument(payload).catch((e) => e);
    await vi.advanceTimersByTimeAsync(20 * 60_000);
    expect(await error).toBeInstanceOf(RateLimitedError);
    expect(fetchMock.mock.calls.length).toBeLessThan(10);
  });

  it("stops at once when cancelled during the wait, without another request", async () => {
    fetchMock.mockResolvedValue(limited("60"));
    const stop = new AbortController();
    const error = queueDocument(payload, { signal: stop.signal }).catch((e) => e);
    await vi.advanceTimersByTimeAsync(5000);
    stop.abort();
    expect(isStopped(await error)).toBe(true);
    await vi.advanceTimersByTimeAsync(120_000);
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("still reports other refusals", async () => {
    fetchMock.mockResolvedValue(reply(500, { error: "Failed to queue chunks", code: "internal_error" }));
    await expect(queueDocument(payload)).rejects.toThrow("Failed to queue chunks [internal_error]");
  });
});

describe("createProgressPoller", () => {
  const row = (id: string, chunksDone: number) => ({ id, status: "processing", chunksDone, chunks: 60, error: null });

  it("reports progress of tracked documents while a call is running, with one request for all", async () => {
    let done = 8;
    const list = vi.fn(async () => [row("a", (done += 8)), row("b", 1), row("other", 5)]);
    const poller = createProgressPoller(list);
    const a = vi.fn(), b = vi.fn();
    poller.track("a", a);
    poller.track("b", b);
    await vi.advanceTimersByTimeAsync(4100);
    expect(list).toHaveBeenCalledTimes(2);
    expect(a.mock.calls.map(([p]) => p.chunksDone)).toEqual([16, 24]);
    expect(a).toHaveBeenLastCalledWith({ status: "processing", chunksDone: 24, chunkCount: 60 });
    expect(b).toHaveBeenCalledTimes(1); // nothing new to report
  });

  it("stops asking when nothing is tracked, and drops an answer that arrives too late", async () => {
    let answer!: (rows: ReturnType<typeof row>[]) => void;
    const list = vi.fn(() => new Promise<ReturnType<typeof row>[]>((r) => (answer = r)));
    const poller = createProgressPoller(list);
    const a = vi.fn();
    const untrack = poller.track("a", a);
    await vi.advanceTimersByTimeAsync(2100);
    untrack();
    answer([row("a", 9)]);
    await vi.advanceTimersByTimeAsync(20_000);
    expect(a).not.toHaveBeenCalled();
    expect(list).toHaveBeenCalledTimes(1);
  });

  it("survives a failed request and never reports progress going backwards", async () => {
    const list = vi.fn().mockRejectedValueOnce(new Error("offline")).mockResolvedValueOnce([row("a", 20)]).mockResolvedValue([row("a", 12)]);
    const a = vi.fn();
    createProgressPoller(list).track("a", a);
    await vi.advanceTimersByTimeAsync(8100);
    expect(a.mock.calls.map(([p]) => p.chunksDone)).toEqual([20]);
  });
});
