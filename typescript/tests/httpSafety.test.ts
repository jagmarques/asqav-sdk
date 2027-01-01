import { createServer } from "node:http";
import type { AddressInfo } from "node:net";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  _resetForTests, Agent, fetchJwks, init, postAppliedAttestation, request, verify, verifySignature,
} from "../src/index.js";
import { RedirectRefusedError, safeFetch, UnsafeUrlError } from "../src/httpSafety.js";
import { jsonResponse } from "./helpers/jsonResponse.js";
import { BAD_ID, ENCODED_ID } from "./helpers/pathIds.js";

const HTTPS_BASE = "https://api.example.test/api/v1";
const AGENT = {
  agent_id: "agt_1", name: "n", public_key: "pk", key_id: "kid",
  algorithm: "ml-dsa-65", capabilities: [], created_at: "2026-01-01",
};
// Every field the calls below read, so each of them has to succeed
const ANSWER = {
  ...AGENT,
  signature: "c2ln", signature_id: "sig_1", action_id: "act_1",
  timestamp: "2026-01-01T00:00:00Z", signed_at: "2026-01-01T00:00:00Z",
  verification_url: "https://verify.test/sig_1", verified: true,
  revoked: false, suspended: false, status: "completed", started_at: "2026-01-01T00:00:00Z",
  applied_attestation: {
    applied_at: "2026-01-01T00:00:00Z", outcome: "success", error_code: null,
    executor_pubkey_b64: "cGs=", executor_algorithm: "ed25519", signature_b64: "c2ln",
  },
};

function agentWithId(agentId: string): Agent {
  return Agent.attach({ ...AGENT, agent_id: agentId });
}

async function endBadSession(): Promise<unknown> {
  const agent = agentWithId("agt_1");
  (agent as unknown as { sessionId: string }).sessionId = BAD_ID;
  return agent.endSession();
}

const ID_CASES: Array<[string, () => Promise<unknown>, string[]]> = [
  ["get agent", () => Agent.get(BAD_ID), [`GET /agents/${ENCODED_ID}`]],
  ["sign", () => agentWithId(BAD_ID).sign({ actionType: "t" }), [`POST /agents/${ENCODED_ID}/sign`]],
  ["countersign agent", () => agentWithId(BAD_ID).countersign("sig_1"), [`POST /agents/${ENCODED_ID}/countersign/sig_1`]],
  ["countersign signature", () => agentWithId("agt_1").countersign(BAD_ID), [`POST /agents/agt_1/countersign/${ENCODED_ID}`]],
  ["revoke", () => agentWithId(BAD_ID).revoke(), [`POST /agents/${ENCODED_ID}/revoke`]],
  ["preflight", () => agentWithId(BAD_ID).preflight("t"), [`GET /agents/${ENCODED_ID}/status`, "GET /policies"]],
  ["end session", endBadSession, [`PATCH /sessions/${ENCODED_ID}`]],
  ["verifySignature", () => verifySignature(BAD_ID), [`GET /verify/${ENCODED_ID}`]],
  ["verify", () => verify(BAD_ID), [`GET /verify/${ENCODED_ID}`]],
  ["applied attestation", () => postAppliedAttestation({
    signatureId: BAD_ID, appliedAt: "2026-01-01T00:00:00Z", outcome: "success",
    executorPubkeyB64: "cGs=", executorAlgorithm: "ed25519", signatureB64: "c2ln",
  }), [`POST /signatures/${ENCODED_ID}/applied-attestation`]],
];

function responseFrom(finalUrl: string | undefined, body: unknown = { ok: true }): Response {
  const response = jsonResponse(body);
  Object.defineProperty(response, "url", { value: finalUrl });
  return response;
}

async function withRedirectServer(
  run: (base: string, hits: string[]) => Promise<void>,
): Promise<void> {
  const hits: string[] = [];
  const server = createServer((req, res) => {
    hits.push(req.url ?? "");
    res.writeHead(302, { Location: "/agents/second" });
    res.end();
  });
  await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
  const { port } = server.address() as AddressInfo;
  try {
    await run(`http://127.0.0.1:${port}/api/v1`, hits);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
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

  it("sends API requests with manual redirect handling", async () => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async () => jsonResponse({ ok: true }));
    init({ apiKey: "sk_test", baseUrl: HTTPS_BASE });
    await request("GET", "/agents");
    const initArg = fetchSpy.mock.calls[0][1] as RequestInit;
    expect(initArg.redirect).toBe("manual");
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
    expect((fetchSpy.mock.calls[0][1] as RequestInit).redirect).toBe("manual");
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

  it.each(ID_CASES)("%s sends the id as one path segment", async (_name, call, requests) => {
    // A verify answer names the signature it was asked for
    const answerTo = (url: string): unknown =>
      url.includes("/verify/") ? { ...ANSWER, signature_id: BAD_ID } : ANSWER;
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(
      async (url) => jsonResponse(String(url).endsWith("/policies") ? [] : answerTo(String(url))),
    );
    init({ apiKey: "sk_test", baseUrl: HTTPS_BASE });
    await call();
    expect(
      fetchSpy.mock.calls.map(([url, options]) => `${options?.method ?? "GET"} ${String(url).replace(HTTPS_BASE, "")}`),
    ).toEqual(requests);
  });

  it("returns the agent that was asked for", async () => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async () => jsonResponse({ ...ANSWER, agent_id: BAD_ID }));
    init({ apiKey: "sk_test", baseUrl: HTTPS_BASE });
    expect((await Agent.get(BAD_ID)).agentId).toBe(BAD_ID);
    expect(fetchSpy.mock.calls.map(([url]) => url)).toEqual([`${HTTPS_BASE}/agents/${ENCODED_ID}`]);
  });

  it.each(["..", ".", ""])("refuses the path identifier %j without a fetch", async (bad) => {
    const fetchSpy = vi.spyOn(globalThis, "fetch");
    init({ apiKey: "sk_test", baseUrl: HTTPS_BASE });
    await expect(Agent.get(bad)).rejects.toThrow(/refusing path identifier/);
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it.each([
    "https://",
    "https:///api/v1",
    "https:/api.example.test",
    "https://\t/api/v1",
    "https://:443/api/v1",
    "https://api.example.test:bad/api/v1",
    "https://api.example.test:99999/api/v1",
  ])("init refuses the base %j", (baseUrl) => {
    expect(() => init({ apiKey: "sk_test", baseUrl })).toThrow(/must use https/);
  });

  it("init takes a base with a space before it, as the Python SDK does", () => {
    expect(() => init({ apiKey: "sk_test", baseUrl: ` ${HTTPS_BASE}` })).not.toThrow();
  });

  it("verify refuses an http API base before any fetch", async () => {
    vi.stubEnv("ASQAV_API_URL", "http://api.example.test/api/v1");
    _resetForTests();
    const fetchSpy = vi.spyOn(globalThis, "fetch");
    await expect(verify("sig_1")).rejects.toThrow(/https/i);
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("verify refuses a base without a host before any fetch", async () => {
    vi.stubEnv("ASQAV_API_URL", "https://");
    _resetForTests();
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockImplementation(async () => jsonResponse({}));
    const error = await verify("sig_1").catch((err: unknown) => err);
    expect(fetchSpy).not.toHaveBeenCalled();
    expect(String(error)).toMatch(/must use https/);
  });

  it("refuses a real 302 without following it for request()", async () => {
    await withRedirectServer(async (base, hits) => {
      init({ apiKey: "sk_test", baseUrl: base });
      await expect(request("GET", "/agents")).rejects.toThrow(/redirect/i);
      expect(hits).toEqual(["/api/v1/agents"]);
    });
  });

  it("refuses a real 302 without following it for verify()", async () => {
    await withRedirectServer(async (base, hits) => {
      init({ apiKey: "sk_test", baseUrl: base });
      await expect(verify("sig_1")).rejects.toThrow(/redirect/i);
      expect(hits).toEqual(["/api/v1/verify/sig_1"]);
    });
  });

  it.each([
    "https://evil.example/api/v1/agents",
    "https://api.example.test:444/api/v1/agents",
    "http://api.example.test/api/v1/agents",
  ])("request refuses a response whose final URL is %s", async (finalUrl) => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async () => responseFrom(finalUrl));
    init({ apiKey: "sk_test", baseUrl: HTTPS_BASE });
    await expect(request("GET", "/agents")).rejects.toThrow(/redirect/i);
    expect(fetchSpy).toHaveBeenCalledTimes(1);
  });

  it.each([
    "https://evil.example/verify/sig_1",
    "https://api.example.test:444/verify/sig_1",
    "http://api.example.test/verify/sig_1",
  ])("verify refuses a response whose final URL is %s", async (finalUrl) => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async () => responseFrom(finalUrl));
    init({ apiKey: "sk_test", baseUrl: HTTPS_BASE });
    await expect(verify("sig_1")).rejects.toThrow(/redirect/i);
    expect(fetchSpy).toHaveBeenCalledTimes(1);
  });

  it.each([
    "https://evil.example/.well-known/jwks.json",
    "https://api.example.test:444/.well-known/jwks.json",
    "http://api.example.test/.well-known/jwks.json",
  ])("fetchJwks refuses a response whose final URL is %s", async (finalUrl) => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async () => responseFrom(finalUrl, { keys: [] }));
    await expect(fetchJwks("https://api.example.test/.well-known/jwks.json")).rejects.toThrow(
      /redirect/i,
    );
    expect(fetchSpy).toHaveBeenCalledTimes(1);
  });
});

describe("safeFetch helper", () => {
  it("refuses an http URL outside loopback before calling fetch", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch");
    await expect(safeFetch("http://api.example.test/x")).rejects.toBeInstanceOf(UnsafeUrlError);
    expect(fetchSpy).not.toHaveBeenCalled();
  });

  it("allows loopback http by default and refuses it when loopback is off", async () => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      .mockImplementation(async () => jsonResponse({ ok: true }));
    await expect(safeFetch("http://127.0.0.1:9/x")).resolves.toBeInstanceOf(Response);
    expect((fetchSpy.mock.calls[0][1] as RequestInit).redirect).toBe("manual");
    await expect(
      safeFetch("http://127.0.0.1:9/x", {}, { allowLoopback: false }),
    ).rejects.toBeInstanceOf(UnsafeUrlError);
    expect(fetchSpy).toHaveBeenCalledTimes(1);
  });

  it("refuses a 3xx status response", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(
      async () => new Response("{}", { status: 302 }),
    );
    await expect(safeFetch("https://api.example.test/x")).rejects.toBeInstanceOf(
      RedirectRefusedError,
    );
  });

  it("refuses a response whose final URL leaves the origin", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async () =>
      responseFrom("https://evil.example/x"),
    );
    await expect(safeFetch("https://api.example.test/x")).rejects.toBeInstanceOf(
      RedirectRefusedError,
    );
  });

  it.each([undefined, ""])("refuses an answer whose URL is %j", async (finalUrl) => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async () => responseFrom(finalUrl));
    await expect(safeFetch("https://api.example.test/x")).rejects.toBeInstanceOf(
      RedirectRefusedError,
    );
  });

  it("accepts a real answer, whose URL fetch fills in", async () => {
    const server = createServer((_req, res) => res.end("{}"));
    await new Promise<void>((resolve) => server.listen(0, "127.0.0.1", resolve));
    const url = `http://127.0.0.1:${(server.address() as AddressInfo).port}/x`;
    try {
      expect((await safeFetch(url)).url).toBe(url);
    } finally {
      await new Promise<void>((resolve) => server.close(() => resolve()));
    }
  });

  it("returns a same-origin 2xx response", async () => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async () =>
      responseFrom("https://api.example.test/x"),
    );
    const response = await safeFetch("https://api.example.test/x");
    expect(response.status).toBe(200);
  });
});
