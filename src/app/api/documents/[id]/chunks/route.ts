import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { listChunks } from "@/lib/api/documents";
import { apiError, validate, withRoute } from "@/lib/api/http";
import { reportError } from "@/lib/errorReporting";
import { setLogUser } from "@/lib/logger";
import { documentIdParamSchema } from "@/lib/api/schemas";

async function getChunks(
  req: Request,
  context: { params: Promise<{ id: string }> }
) {
  const auth = await requireUser(req);
  if (!auth.ok) return auth.response;
  const { supabase } = auth;
  setLogUser(auth.user.id);

  const params = validate(documentIdParamSchema, await context.params);
  if (!params.ok) return params.response;

  try {
    return NextResponse.json({ chunks: await listChunks(supabase, params.data.id) });
  } catch (e) {
    void reportError("load chunks failed", e);
    return apiError(500, "internal_error", "Failed to load chunks", { chunks: [] });
  }
}

export const GET = withRoute("/api/documents/[id]/chunks", getChunks);
