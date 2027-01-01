export const VIEWS = {
  UPLOAD: "upload",
  DOCUMENTS: "documents",
  CHAT: "chat",
  CHUNKS: "chunks",
  ANALYTICS: "analytics",
  PIPELINE: "pipeline",
} as const;

export type View = (typeof VIEWS)[keyof typeof VIEWS];
