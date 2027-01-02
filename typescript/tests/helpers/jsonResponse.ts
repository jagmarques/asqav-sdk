export function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

/** An answer that names its own URL, for a suite whose requests overlap */
export function answerAt(url: URL, body: unknown): Response {
  return Object.defineProperty(jsonResponse(body), "url", { value: url.href });
}
