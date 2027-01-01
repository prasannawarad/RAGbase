import { NextResponse } from "next/server";
import { requireUser } from "@/lib/auth";
import { guardRequest } from "@/lib/apiGuard";
import { bumpUserCacheVersion } from "@/lib/cache";
import { listDocuments } from "@/lib/api/documents";
import { apiError, validate, withRoute } from "@/lib/api/http";
import { documentsQuerySchema } from "@/lib/api/schemas";
import { reportError } from "@/lib/errorReporting";
import { databaseError, setLogUser } from "@/lib/logger";

/**
 * One page of document metadata, newest first (`?limit=&cursor=&status=unfinished`). Full text is only on
 * GET /api/documents/:id. The unfiltered first page also carries account-wide totals, so clients never
 * derive them from the rows they happen to have loaded.
 */
async function getDocuments(req: Request) {
  const auth = await requireUser(req);
  if (!auth.ok) return auth.response;
  setLogUser(auth.user.id);

  const parsed = validate(documentsQuerySchema, Object.fromEntries(new URL(req.url).searchParams));
  if (!parsed.ok) return parsed.response;
  try {
    return NextResponse.json(await listDocuments(auth.supabase, parsed.data));
  } catch (error: unknown) {
    void reportError("list documents failed", error);
    return apiError(500, "internal_error", "Request failed");
  }
}

/** Delete ALL of the caller's documents (RLS scopes it to their own; chunks cascade via FK). */
async function deleteAllDocuments(req: Request) {
  // Wipes everything — the most destructive call in the API.
  const blocked = await guardRequest(req, { name: "documents-delete-all", limit: 5 });
  if (blocked) return blocked;
  const auth = await requireUser(req);
  if (!auth.ok) return auth.response;
  const { supabase, user } = auth;
  setLogUser(user.id);
  try {
    const { error } = await supabase
      .from("documents")
      .delete()
      .neq("id", "00000000-0000-0000-0000-000000000000");

    if (error) throw databaseError("delete all documents", error, error.message);

    await bumpUserCacheVersion(user.id);
    return NextResponse.json({ ok: true });
  } catch (error: unknown) {
    void reportError("delete all documents failed", error);
    return apiError(500, "internal_error", "Request failed");
  }
}

export const GET = withRoute("/api/documents", getDocuments);
export const DELETE = withRoute("/api/documents", deleteAllDocuments);
