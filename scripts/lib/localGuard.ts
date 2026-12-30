/** Guard for scripts that create accounts or write data: by default they only touch this machine. */

const LOCAL_HOSTS = new Set(["localhost", "127.0.0.1", "[::1]"]);

export function isLocalUrl(value: string): boolean {
  try {
    const url = new URL(value);
    return (url.protocol === "http:" || url.protocol === "https:") && LOCAL_HOSTS.has(url.hostname);
  } catch {
    return false;
  }
}

/** Labels of the targets that are not on this machine; empty means safe to proceed. */
export function remoteTargets(targets: Record<string, string>): string[] {
  return Object.entries(targets)
    .filter(([, url]) => !isLocalUrl(url))
    .map(([name, url]) => `${name} (${url})`);
}
