import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { guardRequest } from "@/lib/apiGuard";
import { bumpUserCacheVersion } from "@/lib/cache";
import { getDocument } from "@/lib/api/documents";
import { apiError, validate, withRoute } from "@/lib/api/http";
import { reportError } from "@/lib/errorReporting";
import { databaseError, setLogUser } from "@/lib/logger";
import { documentIdParamSchema } from "@/lib/api/schemas";

/** One document including its full text (the list endpoint only returns a preview). */
async function getOne(
  req: Request,
  context: { params: Promise<{ id: string }> }
) {
  const auth = await requireUser(req);
  if (!auth.ok) return auth.response;
  setLogUser(auth.user.id);
  const params = validate(documentIdParamSchema, await context.params);
  if (!params.ok) return params.response;

  try {
    const document = await getDocument(auth.supabase, params.data.id);
    if (!document) return apiError(404, "not_found", "Document not found");
    return NextResponse.json({ document });
  } catch (e) {
    void reportError("load document failed", e);
    return apiError(500, "internal_error", "Failed to load document");
  }
}

async function deleteDocument(
  req: Request,
  context: { params: Promise<{ id: string }> }
) {
  // Destructive — same-origin only, and rate-limited against delete storms.
  const blocked = await guardRequest(req, { name: "documents-delete", limit: 20 });
  if (blocked) return blocked;
  const auth = await requireUser(req);
  if (!auth.ok) return auth.response;
  const { supabase, user } = auth;
  setLogUser(user.id);

  const params = validate(documentIdParamSchema, await context.params);
  if (!params.ok) return params.response;

  try {
    const { error } = await supabase.from("documents").delete().eq("id", params.data.id);
    if (error) throw databaseError("delete document", error, error.message);
    await bumpUserCacheVersion(user.id);
    return NextResponse.json({ ok: true });
  } catch (e) {
    void reportError("delete document failed", e);
    return apiError(500, "internal_error", "Failed to delete document");
  }
}

export const GET = withRoute("/api/documents/[id]", getOne);
export const DELETE = withRoute("/api/documents/[id]", deleteDocument);
