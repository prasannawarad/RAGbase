import { Langfuse } from "langfuse";
import type { LangfuseTraceClient } from "langfuse";
import { traceMask } from "@/lib/llmSecurity/redact";
import { bindRequestContext, logger } from "@/lib/logger";

/**
 * Optional Langfuse tracing. Enabled only when LANGFUSE_SECRET_KEY and
 * LANGFUSE_PUBLIC_KEY are set — otherwise every helper is a no-op so the
 * app runs unchanged without an account.
 *
 * Inputs and outputs are redacted before they leave the process (see llmSecurity/redact.ts);
 * LANGFUSE_RAW_CONTENT=true opts out.
 *
 * Server-side only (keys are secret); never import from "use client" modules.
 */

let client: Langfuse | null | undefined;

export function isTracingEnabled(): boolean {
  return Boolean(process.env.LANGFUSE_SECRET_KEY && process.env.LANGFUSE_PUBLIC_KEY);
}

export function getLangfuse(): Langfuse | null {
  if (client !== undefined) return client;
  if (!isTracingEnabled()) {
    client = null;
    return client;
  }
  client = new Langfuse({
    secretKey: process.env.LANGFUSE_SECRET_KEY,
    publicKey: process.env.LANGFUSE_PUBLIC_KEY,
    baseUrl: process.env.LANGFUSE_BASEURL || "https://cloud.langfuse.com",
    mask: traceMask,
  });
  return client;
}

export function startTrace(
  name: string,
  opts?: { input?: unknown; metadata?: Record<string, unknown>; sessionId?: string; tags?: string[] }
): LangfuseTraceClient | null {
  const lf = getLangfuse();
  if (!lf) return null;
  return lf.trace({ name, ...opts });
}

/** Batched events are lost on serverless unless flushed before the response ends. */
export async function flushTraces(): Promise<void> {
  const lf = getLangfuse();
  if (!lf) return;
  try {
    await lf.flushAsync();
  } catch (e) {
    logger.warn("trace flush failed", { err: e });
  }
}

export type StreamEnd = {
  /** Everything forwarded before the stream ended (partial unless `completed`). */
  text: string;
  outcome: "completed" | "aborted" | "error";
  bytes: number;
  error?: unknown;
};

/**
 * Pass-through wrapper for a UTF-8 text stream that calls `onEnd` exactly once, however the
 * stream ends: source finished, source failed mid-way, or the client went away (which also
 * cancels the source). Bytes are forwarded untouched. On completion and error `onEnd` is
 * awaited before the response closes, so serverless trace flushing still happens.
 *
 * A failed source errors the response with a generic message: the framework prints whatever
 * reaches it, and provider errors can contain the prompt. `onEnd` gets the original.
 *
 * Pass the request's `signal`: a client that leaves before the response headers are sent gets
 * a stream that is never read or cancelled, and only the signal reveals it.
 */
export function tapTextStream(
  source: ReadableStream<Uint8Array>,
  onEnd: (end: StreamEnd) => Promise<void> | void,
  signal?: AbortSignal
): ReadableStream<Uint8Array> {
  const reader = source.getReader();
  const decoder = new TextDecoder();
  const inRequest = bindRequestContext();
  let text = "";
  let bytes = 0;
  let ended = false;

  const end = (outcome: StreamEnd["outcome"], error?: unknown) => {
    if (ended) return Promise.resolve();
    ended = true;
    text += decoder.decode();
    return inRequest(async () => {
      try {
        await onEnd({ text, outcome, bytes, ...(outcome === "error" && { error }) });
      } catch (e) {
        logger.warn("stream end handler failed", { err: e });
      }
    });
  };

  const abandon = (reason: unknown) => {
    if (ended) return Promise.resolve();
    const finished = end("aborted");
    void reader.cancel(reason).catch(() => {});
    return finished;
  };
  const onAbort = () => void abandon(signal?.reason);
  if (signal?.aborted) onAbort();
  else signal?.addEventListener("abort", onAbort, { once: true });

  return new ReadableStream<Uint8Array>({
    async pull(controller) {
      try {
        const { done, value } = await reader.read();
        if (ended) return controller.close(); // abandoned while the read was pending
        if (done) {
          await end("completed");
          controller.close();
          return;
        }
        text += decoder.decode(value, { stream: true });
        bytes += value.byteLength;
        controller.enqueue(value);
      } catch (e) {
        if (ended) return;
        await end("error", e);
        controller.error(new Error("upstream stream failed"));
      }
    },
    async cancel(reason) {
      await abandon(reason);
    },
  });
}
