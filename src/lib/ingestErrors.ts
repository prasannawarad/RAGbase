import { serializeError } from "./logger";

/**
 * What a user is told when indexing fails. The provider's or database's own text is never stored or sent:
 * it holds quota names and URLs, and can quote the document. The route logs the cause where it is thrown.
 */
export const INGEST_ERRORS = {
  quota: "the embedding service has reached its rate limit or quota",
  unavailable: "the embedding service is not available right now",
  setup: "the embedding service is not set up correctly on this server",
  other: "something went wrong while indexing it",
} as const;

export function ingestErrorMessage(error: unknown): string {
  const { provider, status, code } = serializeError(error);
  if (code === "NOT_CONFIGURED") return INGEST_ERRORS.setup;
  if (!provider) return INGEST_ERRORS.other;
  if (status === 429 || code === "RESOURCE_EXHAUSTED") return INGEST_ERRORS.quota;
  // No status: the request failed, or its answer could not be read.
  if (status === undefined || status >= 500) return INGEST_ERRORS.unavailable;
  // Gemini answers a wrong key with a plain 400, so only its text tells.
  const wrongKey = status === 400 && error instanceof Error && /^API key /i.test(error.message);
  return status === 401 || status === 403 || wrongKey ? INGEST_ERRORS.setup : INGEST_ERRORS.other;
}
