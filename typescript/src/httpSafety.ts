// URL, path-id and redirect guards for Asqav API and JWKS requests.

const LOOPBACK_HOSTS = new Set(["localhost", "127.0.0.1", "::1"]);

function isLoopbackHost(hostname: string): boolean {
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
  // %2E%2E decodes back to .., so refuse dot segments outright
  if (value === "" || value === "." || value === "..") {
    throw new Error(`refusing path identifier ${JSON.stringify(value)}: not a valid id`);
  }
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

export class UnsafeUrlError extends Error {
  constructor(url: string) {
    super(`URL must use https (http is allowed only for loopback API hosts): ${url}`);
    this.name = "UnsafeUrlError";
  }
}

export class RedirectRefusedError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "RedirectRefusedError";
  }
}

/** True when safeFetch itself refused, as opposed to a network failure. */
export function isRefusedFetch(err: unknown): err is UnsafeUrlError | RedirectRefusedError {
  return err instanceof UnsafeUrlError || err instanceof RedirectRefusedError;
}

/** Fetch a service URL with https, same-origin and 3xx redirect guards. */
export async function safeFetch(
  url: string,
  init: RequestInit = {},
  options: { allowLoopback?: boolean } = {},
): Promise<Response> {
  if (!isAllowedServiceUrl(url, options)) throw new UnsafeUrlError(url);
  const response = await fetch(url, { ...init, redirect: "manual" });
  if (!isSameOrigin(url, response.url)) {
    throw new RedirectRefusedError(`refusing response redirected away from ${url}`);
  }
  if (response.status >= 300 && response.status < 400) {
    throw new RedirectRefusedError(`refusing redirect from ${url} (HTTP ${response.status})`);
  }
  return response;
}
