import type { Instrumentation } from "next";

/**
 * Catches what the route wrapper (`withRoute`) can't: errors thrown while rendering pages or
 * in handlers that bypass it. Node runtime only; the logger needs node:async_hooks.
 */
export const onRequestError: Instrumentation.onRequestError = async (error, request, context) => {
  if (process.env.NEXT_RUNTIME === "nodejs") {
    // Next's wrapper for a response stream that failed mid-way; the route already reported it.
    if (error instanceof Error && error.message === "failed to pipe response") return;
    const [{ reportError }, { resolveRequestId }] = await Promise.all([
      import("@/lib/errorReporting"),
      import("@/lib/logger"),
    ]);
    const header = request.headers["x-request-id"];
    await reportError("unhandled server error", error, {
      // routePath is the file-system pattern, so no ids or query strings.
      route: context.routePath,
      method: request.method,
      // Only a caller-supplied id can match other log lines; don't invent one here.
      ...(typeof header === "string" && resolveRequestId(header) === header && { requestId: header }),
    });
  }
};
