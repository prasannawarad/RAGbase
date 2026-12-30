/**
 * Content-Security-Policy for every document this app serves. Pure: the middleware supplies the nonce.
 *
 * Why a nonce and not hashes: Next writes its page data into inline <script>s whose content changes per
 * build and per page, so their hashes are not known when the header is configured. The cost is that pages
 * render per request; the middleware already validates the session on every page request, so little is lost.
 */

/** pdf.js is loaded from the CDN by RAGBase.tsx. Exact files, not the host: cdnjs also serves CSP-bypass gadgets. */
export const PDFJS_SCRIPTS = [
  "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.min.js",
  "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js",
] as const;

export type CspOptions = {
  nonce: string;
  /** The URL the BROWSER uses (NEXT_PUBLIC_SUPABASE_URL), not the server-side override. */
  supabaseUrl?: string;
  /** Development relaxation: React and webpack HMR need eval; Safari needs ws: spelled out. */
  isDev?: boolean;
};

/** URL parsing lets `;`, `,` and `*` through in a host. In a CSP those add directives or match every host. */
const PLAIN_HOST = /^[a-z0-9_-]+(\.[a-z0-9_-]+)*$/;

/** Origin plus its WebSocket twin, or nothing when the value is not an http(s) URL with a plain host. */
function supabaseSources(value: string | undefined): string[] {
  if (!value) return [];
  try {
    const url = new URL(value.trim());
    if (url.protocol !== "https:" && url.protocol !== "http:") return [];
    if (!PLAIN_HOST.test(url.hostname)) return [];
    return [url.origin, url.origin.replace(/^http/, "ws")];
  } catch {
    return [];
  }
}

export function buildCsp({ nonce, supabaseUrl, isDev = false }: CspOptions): string {
  const directives: Record<string, string[]> = {
    "default-src": ["'self'"],
    "script-src": ["'self'", `'nonce-${nonce}'`, ...PDFJS_SCRIPTS, ...(isDev ? ["'unsafe-eval'"] : [])],
    // pdf.js wraps its cross-origin worker in a blob: that calls importScripts(). The blob inherits this
    // policy, so what it can import is still limited by script-src.
    "worker-src": ["'self'", "blob:"],
    // The UI is built on style={{…}} attributes, which cannot carry a nonce.
    "style-src": ["'self'", "'unsafe-inline'"],
    "img-src": ["'self'", "data:", "blob:"],
    "font-src": ["'self'"],
    "connect-src": ["'self'", ...supabaseSources(supabaseUrl), ...(isDev ? ["ws:"] : [])],
    "object-src": ["'none'"],
    "base-uri": ["'none'"],
    "form-action": ["'self'"],
    "frame-ancestors": ["'none'"],
  };
  return Object.entries(directives)
    .map(([name, sources]) => `${name} ${sources.join(" ")}`)
    .join("; ");
}

/** 128 random bits, base64. Must be new for every response. */
export function createNonce(): string {
  return btoa(String.fromCharCode(...crypto.getRandomValues(new Uint8Array(16))));
}
