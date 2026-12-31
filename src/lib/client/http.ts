export function errorToMessage(err: unknown): string {
  if (err instanceof Error) return err.message || "Unknown error";
  if (typeof err === "string") return err;
  if (!err || typeof err !== "object") return "Unknown error";

  // Browser Event / ErrorEvent / PromiseRejectionEvent sometimes bubbles up here.
  const anyErr = err as Record<string, unknown>;
  const msg =
    (typeof anyErr.message === "string" && anyErr.message) ||
    (typeof anyErr.type === "string" && anyErr.type) ||
    (typeof anyErr.name === "string" && anyErr.name) ||
    "";
  if (msg) return msg;

  try {
    return JSON.stringify(err);
  } catch {
    return "Unknown error";
  }
}

/** Single read of JSON body; avoids crashes on HTML/plain error pages. */
export async function readJsonOnce<T>(res: Response): Promise<{ parsed: T | null; parseError: boolean }> {
  try {
    const parsed = (await res.json()) as T;
    return { parsed, parseError: false };
  } catch {
    return { parsed: null, parseError: true };
  }
}

/** Resolves after `ms`; rejects at once with the signal's reason when it is aborted. */
export const sleep = (ms: number, signal?: AbortSignal) =>
  new Promise<void>((resolve, reject) => {
    if (signal?.aborted) return reject(signal.reason);
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal!.reason);
    };
    const timer = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
