import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { _resetForTests, Agent, fetchJwks, init, request } from "../src/index.js";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

beforeEach(() => {
  vi.stubEnv("ASQAV_API_KEY", "fixture-key-not-a-credential");
  vi.stubEnv("ASQAV_API_URL", undefined);
  vi.stubEnv("ASQAV_API_BASE", undefined);
  vi.stubEnv("ASQAV_CREDENTIALS_PATH", `/tmp/asqav-sec-${process.pid}-${Date.now()}`);
  _resetForTests();
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllEnvs();
  _resetForTests();
});

describe("transport URL and redirect safety", () => {
  it("refuses an http API base outside loopback", () => {
    expect(() =>
      init({ apiKey: "sk_test", baseUrl: "http://api.example.test/api/v1" }),
    ).toThrow(/https/i);
  });

  it("allows an http API base on loopback", () => {
    expect(() =>
      init({ apiKey: "sk_test", baseUrl: "http://127.0.0.1:9/api/v1" }),
    ).not.toThrow();
  });

  it("sends API requests with redirect error", async () => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async () => jsonResponse({ ok: true }));
    init({ apiKey: "sk_test", baseUrl: "https://api.example.test/api/v1" });
    await request("GET", "/agents");
    const initArg = fetchSpy.mock.calls[0][1] as RequestInit;
    expect(initArg.redirect).toBe("error");
    expect(new Headers(initArg.headers).get("x-api-key")).toBe("sk_test");
  });

  it("fetchJwks refuses http and redirects while accepting https", async () => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async () => jsonResponse({ keys: [] }));
    await expect(
      fetchJwks("http://api.example.test/.well-known/jwks.json"),
    ).rejects.toThrow(/https/i);
    await expect(
      fetchJwks("http://127.0.0.1:9/.well-known/jwks.json"),
    ).rejects.toThrow(/https/i);
    expect(fetchSpy).not.toHaveBeenCalled();

    const ok = await fetchJwks("https://api.example.test/.well-known/jwks.json");
    expect(ok).toEqual({ keys: [] });
    expect((fetchSpy.mock.calls[0][1] as RequestInit).redirect).toBe("error");
  });

  it("fetchJwks refuses a redirect response", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async () =>
      new Response("{}", {
        status: 302,
        headers: { Location: "http://api.example.test/.well-known/jwks.json" },
      }),
    );
    await expect(
      fetchJwks("https://api.example.test/.well-known/jwks.json"),
    ).rejects.toThrow(/redirect/i);
  });

  it("encodes dot-segment path identifiers", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async () =>
      jsonResponse({
        agent_id: "agt_fixture",
        name: "n",
        public_key: "pk",
        key_id: "kid",
        algorithm: "ml-dsa-65",
        capabilities: [],
        created_at: "2026-01-01",
      }),
    );
    init({ apiKey: "sk_test", baseUrl: "https://api.example.test/api/v1" });
    await Agent.get("../suspend");
    const url = String(fetchSpy.mock.calls[0][0]);
    expect(url).toContain("/agents/..%2Fsuspend");
    expect(url).not.toContain("/../");
  });
});
