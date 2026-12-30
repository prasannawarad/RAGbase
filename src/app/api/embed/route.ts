import { NextResponse } from "next/server";
import { embedTexts } from "@/lib/gemini";
import { mockEmbeddingsForTexts } from "@/lib/embedFallback";
import { guardRequest, guardUser } from "@/lib/apiGuard";
import { requireUser } from "@/lib/auth";
import { parseBody, withRoute } from "@/lib/api/http";
import { addLogFields, logger, setLogUser } from "@/lib/logger";
import { embedSchema } from "@/lib/api/schemas";

async function embed(req: Request) {
  const blocked = await guardRequest(req, { name: "embed", limit: 20 });
  if (blocked) return blocked;
  // Burns LLM / embedding quota — signed-in users only.
  const auth = await requireUser(req);
  if (!auth.ok) return auth.response;
  setLogUser(auth.user.id);
  const perUser = await guardUser(auth.user.id, { name: "embed", limit: 20 });
  if (perUser) return perUser;

  const parsed = await parseBody(req, embedSchema);
  if (!parsed.ok) return parsed.response;
  const { texts } = parsed.data;

  // `degraded` tells the caller these vectors are deterministic noise, not real embeddings.
  try {
    const embeddings = await embedTexts(texts);
    return NextResponse.json({ embeddings, degraded: false, embeddingSource: "gemini" });
  } catch (e) {
    logger.warn("embedding fallback: serving MOCK vectors", {
      degraded: true,
      embeddingSource: "mock-fallback",
      count: texts.length,
      err: e,
    });
    addLogFields({ degraded: true, embeddingSource: "mock-fallback" });
    const embeddings = mockEmbeddingsForTexts(texts);
    return NextResponse.json({ embeddings, degraded: true, embeddingSource: "mock-fallback" });
  }
}

export const POST = withRoute("/api/embed", embed);
