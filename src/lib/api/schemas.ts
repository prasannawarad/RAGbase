import { z } from "zod";

/**
 * API request contracts — the single source of truth for what each route accepts.
 * Kept free of server-only imports so the schemas are unit-testable and could be
 * shared with the client later.
 */

export const LIMITS = {
  /** Max raw request body, in bytes, by route class. */
  bodyBytesDefault: 256 * 1024,
  bodyBytesIngest: 6 * 1024 * 1024,
  documentName: 255,
  fileType: 50,
  chunksPerIngest: 3000,
  chunkChars: 4000,
  query: 2000,
  topKMax: 50,
  sourcesPerAnswer: 50,
  embedTexts: 100,
  embedTextChars: 8000,
  historyTurns: 6,
  historyTurnChars: 4000,
  documentsPageDefault: 50,
  documentsPageMax: 100,
} as const;

const uuid = z.string().uuid();

/**
 * An array whose length is checked before its elements. Plain `z.array(item).max(n)` still validates every
 * element of an array that is already too long and reports each bad one: 6 MB of `[1,1,…]` became a 211 MB
 * reply and could exhaust the server's memory (zod 3, GHSA-mrhx-c7xc-m3w5). Use this for every request array.
 */
const boundedArray = <T extends z.ZodTypeAny>(item: T, { min = 0, max }: { min?: number; max: number }) =>
  z.array(z.unknown()).min(min).max(max).pipe(z.array(item));

export const ingestSchema = z.object({
  documentName: z.string().trim().min(1).max(LIMITS.documentName),
  chunks: boundedArray(z.string().trim().min(1).max(LIMITS.chunkChars), { min: 1, max: LIMITS.chunksPerIngest }),
  fileType: z.string().trim().min(1).max(LIMITS.fileType).optional(),
  pages: z.number().int().nonnegative().nullable().optional(),
});
export type IngestInput = z.infer<typeof ingestSchema>;

export const retrieveSchema = z.object({
  query: z.string().trim().min(1).max(LIMITS.query),
  topK: z.number().int().min(1).max(LIMITS.topKMax).optional(),
  useHybrid: z.boolean().optional(),
  rerank: z.boolean().optional(),
  rewrite: z.boolean().optional(),
  filterDocumentId: uuid.nullish(),
});
export type RetrieveInput = z.infer<typeof retrieveSchema>;

const history = boundedArray(
  z.object({
    role: z.enum(["user", "assistant"]),
    text: z.string().max(LIMITS.historyTurnChars),
  }),
  { max: LIMITS.historyTurns }
);

/**
 * The client names what to answer from (chunk ids, in [Source N] order, or a document id); the server
 * loads the text and writes the prompt. There is no field for a prompt or for context text, so a caller
 * can't change the instructions or supply its own "retrieved" passages.
 */
export const chatSchema = z.discriminatedUnion("mode", [
  z.object({
    mode: z.literal("answer"),
    question: z.string().trim().min(1).max(LIMITS.query),
    chunkIds: boundedArray(uuid, { max: LIMITS.sourcesPerAnswer }),
    history: history.optional(),
  }),
  z.object({ mode: z.literal("summary"), documentId: uuid }),
]);
export type ChatInput = z.infer<typeof chatSchema>;

/**
 * Agent mode: the client sends the *question*, not a prompt — the server owns retrieval and
 * every prompt, so a caller can't inject arbitrary instructions or context.
 */
export const agentSchema = z.object({
  question: z.string().trim().min(1).max(LIMITS.query),
  topK: z.number().int().min(1).max(20).optional(),
  useHybrid: z.boolean().optional(),
  filterDocumentId: uuid.nullish(),
  /** false = stop after the graph (context only, no answer LLM call) — for retrieval-only evals. */
  answer: z.boolean().optional(),
  history: history.optional(),
});
export type AgentInput = z.infer<typeof agentSchema>;

export const embedSchema = z.object({
  texts: boundedArray(z.string().max(LIMITS.embedTextChars), { min: 1, max: LIMITS.embedTexts }),
});
export type EmbedInput = z.infer<typeof embedSchema>;

export const documentIdParamSchema = z.object({ id: uuid });

/**
 * GET /api/documents paging. The cursor is the last row's sort key, `<uploaded_at>_<id>`, so a page
 * boundary stays put while documents are added or removed. Both parts are strictly validated because
 * they go into a PostgREST filter string. The timestamp stays text: a JS Date would drop microseconds.
 */
/** Postgres has no year 0000 and refuses offsets of 16 hours or more; ISO validation alone allows both. */
const POSTGRES_TIMESTAMP = /^(?!0000).*(Z|[+-](0\d|1[0-5]):[0-5]\d)$/;

const documentCursor = z.string().max(100).refine((value) => {
  const [uploadedAt, id, ...rest] = value.split("_");
  return !rest.length && z.string().regex(POSTGRES_TIMESTAMP).datetime({ offset: true }).safeParse(uploadedAt).success && uuid.safeParse(id).success;
}, "Malformed cursor");

/** `+00:00` becomes `Z`: a raw `+` in a query string decodes to a space. */
export const encodeDocumentCursor = (row: { uploaded_at: string; id: string }) =>
  `${row.uploaded_at.replace(/\+00:00$/, "Z")}_${row.id}`;

export const documentsQuerySchema = z.object({
  limit: z.coerce.number().int().min(1).max(LIMITS.documentsPageMax).optional(),
  cursor: documentCursor.optional(),
  /** Only documents still waiting for embeddings, so the client can resume them wherever they are in the list. */
  status: z.literal("unfinished").optional(),
});
export type DocumentsQuery = z.infer<typeof documentsQuerySchema>;
