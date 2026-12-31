/**
 * Which addresses an answer may contain. An injected instruction can only send data out through a URL the
 * user follows, and data makes the URL different from the one in the document. So a URL is allowed only
 * when it appears, exactly, in the text the answer was made from.
 */

/** Ends a URL: spaces, quotes, angle and square brackets, table bars, and CJK punctuation. */
const URL_CHAR = "[^\\s<>\"'`|\\\\\\[\\]\u3010\u3011\uff3b\uff3d\uff08\uff09\u3001\u3002\uff0c\u201c\u201d\u2018\u2019\u00ab\u00bb]";
/** Could this continue a URL that stands right before it? */
export const isUrlChar = (c: string) => new RegExp(`^${URL_CHAR}`).test(c);
export const SCHEMES = ["https://", "http://", "ftp://", "wss://", "ws://", "file://"];
/** `https://...` at the current position. */
export const FULL_URL = new RegExp(`(?:https?|ftp|wss?|file)://${URL_CHAR}*`, "iy");
/** What follows a host written without a scheme: `/path`, `?query`, `#fragment`. */
export const TAIL = new RegExp(`[/?#]${URL_CHAR}*`, "y");
export const GLUED_URL = /(?=(?:https?|ftp|wss?|file):\/\/)/i;
export const WORD_CHAR = /[\p{L}\p{N}.:_-]/u;
export const HOST = /^(?:[\p{L}\p{N}_-]+\.)+\p{L}{2,24}(?::\d{1,5})?$/u;

/** A Markdown link target that leads somewhere, as opposed to `callbacks[i](event)`. */
export const looksLikeTarget = (target: string) =>
  /^\s*<?(?:[a-z][a-z0-9+.-]{0,20}:\/\/|\/\/|www\.|(?:data|javascript|vbscript|mailto|tel|blob):|(?:[\p{L}\p{N}_-]+\.)+\p{L}{2,24}(?::\d{1,5})?[/?#])/iu.test(target);

/** Punctuation after a URL belongs to the sentence, and so does a `)` that was not opened inside it. */
export function splitTrailing(url: string): [url: string, trailing: string] {
  let end = url.length;
  for (; end > 0; end--) {
    const c = url[end - 1]!;
    if (c === ")") {
      const inside = url.slice(0, end);
      if (inside.split("(").length >= inside.split(")").length) break;
    } else if (!".,;:!?*_~".includes(c)) break;
  }
  return [url.slice(0, end), url.slice(end)];
}

/** Characters nobody sees can carry data. */
export const visible = (text: string) => text.replace(/\p{Cf}/gu, "");
const SCHEME = /^\s*(?:[a-z]+:)?\/\//i;

/** One spelling per address: no scheme, host in lower case, plain hyphens (models write U+2011), no final slash. */
function canonical(url: string): string {
  const plain = splitTrailing(visible(url).normalize("NFKC"))[0].replace(/\p{Pd}/gu, "-").replace(/&amp;/g, "&");
  const bare = plain.replace(SCHEME, "");
  const host = bare.match(/^[^/?#]*/)![0];
  return (host.toLowerCase() + bare.slice(host.length)).replace(/\/$/, "");
}
/** As written, minus hidden characters, the scheme and the sentence's punctuation. */
const written = (url: string) => splitTrailing(visible(url))[0].replace(SCHEME, "");
const hostOf = (url: string) => canonical(url).match(/^[^/?#]*/)![0];

export type AllowedUrls = {
  /**
   * The address as the texts spell it, with the scheme of `url`; null when they don't have it. When they spell
   * it in several ways, the one `url` uses wins if it is among them, otherwise the first. Sending this
   * instead of the model's own spelling leaves no room for data in letter case, hyphens or hidden characters.
   */
  spelling(url: string): string | null;
  /**
   * Do the texts link to this host, with a scheme or `www.`? Then another path on it is a changed address.
   * A bare `Next.js` or `main.py` is no host, and `Next.js/React` is ordinary text.
   */
  knowsHost(host: string): boolean;
};

/** Every address in `texts` (the sources, and the question: a user may ask about a URL). */
export function urlsIn(texts: Iterable<string>): AllowedUrls {
  const urls = new Map<string, string>();
  const spellings = new Set<string>();
  const hosts = new Set<string>();
  const found = new RegExp(`(?:https?|ftp|wss?|file)://${URL_CHAR}+|(?<![\\p{L}\\p{N}.:_@-])(?:[\\p{L}\\p{N}_-]{1,63}\\.){1,8}\\p{L}{2,24}(?::\\d{1,5})?(?:[/?#]${URL_CHAR}*)?`, "giu");
  for (const text of texts) {
    for (const [url] of text.matchAll(found)) {
      const key = canonical(url);
      const spelled = written(url);
      spellings.add(spelled);
      if (!urls.has(key)) urls.set(key, spelled);
      if (/^(?:[a-z]+:\/\/|www\.)/i.test(url)) hosts.add(hostOf(url));
    }
  }
  const spelling = (url: string) => {
    const own = written(url);
    const known = spellings.has(own) ? own : urls.get(canonical(url));
    return known === undefined ? null : (visible(url).match(SCHEME)?.[0].toLowerCase() ?? "") + known;
  };
  return { spelling, knowsHost: (host) => hosts.has(hostOf(host)) };
}
