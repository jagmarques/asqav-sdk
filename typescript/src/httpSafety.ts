const LOOPBACK_HOSTS = new Set(["localhost", "127.0.0.1", "::1"]);

export function isLoopbackHost(hostname: string): boolean {
  return LOOPBACK_HOSTS.has(hostname.replace(/^\[|\]$/g, "").toLowerCase());
}

/** True for https URLs, plus http only when the host is loopback. */
export function isAllowedServiceUrl(
  raw: string,
  options: { allowLoopback?: boolean } = {},
): boolean {
  let parsed: URL;
  try {
    parsed = new URL(raw);
  } catch {
    return false;
  }
  if (parsed.protocol === "https:") return true;
  const allowLoopback = options.allowLoopback ?? true;
  return allowLoopback && parsed.protocol === "http:" && isLoopbackHost(parsed.hostname);
}

/** Percent-encode one path identifier so a slash cannot add a route segment. */
export function pathSegment(value: string): string {
  return encodeURIComponent(value);
}

/** Compare scheme, host and port when a fetch response reports its final URL. */
export function isSameOrigin(requested: string, actual: string | null | undefined): boolean {
  if (!actual) return true;
  try {
    const a = new URL(requested);
    const b = new URL(actual);
    return a.protocol === b.protocol && a.host === b.host;
  } catch {
    return false;
  }
}
