/**
 * Redirect to a fixed path in this app. The Location stays relative on purpose: under `next start` and
 * Docker, request.url holds the address the server is bound to (0.0.0.0, localhost), not the one the
 * browser used, and the CSP's form-action blocks a form whose redirect leaves the page's origin.
 * Never pass a value taken from the request, or this becomes an open redirect.
 */
export function redirectWithin(path: "/" | "/login" | "/login?error=confirmation_failed", status: 303 | 307) {
  return new Response(null, { status, headers: { Location: path } });
}
