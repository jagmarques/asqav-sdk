import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import {
  Agent,
  AsqavError,
  AsqavResponseError,
  _errorMessage,
  _resetForTests,
  _signatureValid,
  fetchJwks,
  init,
  listRejectedAttempts,
  listSessions,
  postAppliedAttestation,
  verify,
  verifySignature,
} from "../src/index.js";

const agentBody = {
  agent_id: "agt_1", name: "test", public_key: "pk", key_id: "kid", algorithm: "ml-dsa-65",
  capabilities: [], created_at: "2026-01-01T00:00:00Z",
};
const signBody = {
  signature: "s", signature_id: "sig_1", action_id: "act_1", timestamp: "2026-01-01T00:00:00Z",
  verification_url: "https://example.test/verify/sig_1",
  co_signatures: [{ agent_id: "agt_2", signature: "s2", signed_at: "2026-01-01T00:00:00Z" }],
};
const sessionBody = { session_id: "ses_1", agent_id: "agt_1", status: "active", started_at: "2026-01-01T00:00:00Z" };
const verifyBody = {
  signature_id: "sig_1", agent_id: "agt_1", algorithm: "ml-dsa-65", signed_at: "2026-01-01T00:00:00Z",
  verified: true, verification_url: "https://example.test/verify/sig_1",
  verification_detail: { signature_valid: true, validation_label: "valid" },
};
const attestationBody = {
  signature_id: "sig_1",
  applied_attestation: {
    applied_at: "2026-01-01T00:00:00Z", outcome: "applied", error_code: null,
    executor_pubkey_b64: "cGs=", executor_algorithm: "ed25519", signature_b64: "cw==",
  },
};
const rejectedBody = { total: 1, limit: 10, offset: 0, items: [{ id: 1, created_at: "2026-01-01T00:00:00Z" }] };

const agent = (): Agent => Agent.attach(agentBody);
const calls: Array<[string, unknown, () => Promise<unknown>]> = [
  ["Agent.create", agentBody, () => Agent.create({ name: "test" })],
  ["Agent.get", agentBody, () => Agent.get("agt_1")],
  ["sign", signBody, () => agent().sign({ actionType: "api:call" })],
  ["countersign", signBody, () => agent().countersign("sig_1")],
  ["startSession", sessionBody, () => agent().startSession()],
  ["verifySignature", verifyBody, () => verifySignature("sig_1")],
  ["verify", verifyBody, () => verify("sig_1")],
  ["postAppliedAttestation", attestationBody, () => postAppliedAttestation({
    signatureId: "sig_1", appliedAt: "2026-01-01T00:00:00Z", outcome: "success",
    executorPubkeyB64: "cGs=", executorAlgorithm: "ed25519", signatureB64: "cw==",
  })],
  ["listRejectedAttempts", rejectedBody, () => listRejectedAttempts()],
  ["listSessions", [sessionBody], () => listSessions()],
  ["fetchJwks", { keys: [] }, () => fetchJwks("https://example.test/jwks.json")],
];

function answer(text: string, status = 200): void {
  vi.spyOn(globalThis, "fetch").mockImplementation(async () => new Response(text, { status }));
}

async function outcome(run: () => Promise<unknown>): Promise<unknown> {
  try {
    return { value: await run() };
  } catch (err) {
    return err;
  }
}

/** Every copy of the body with one member, at any depth, changed or gone. */
function* changed(body: unknown): Generator<unknown> {
  for (const other of [null, 5, "x", true, [], [null], {}, { toString: 1 }]) yield other;
  if (body === null || typeof body !== "object") return;
  for (const key of Object.keys(body)) {
    const copy = (): Record<string, unknown> => (Array.isArray(body) ? [...body] : { ...body }) as Record<string, unknown>;
    const without = copy();
    delete without[key];
    yield without;
    for (const inner of changed((body as Record<string, unknown>)[key])) {
      const next = copy();
      next[key] = inner;
      yield next;
    }
  }
}

beforeEach(() => {
  _resetForTests();
  init({ apiKey: "sk_test", baseUrl: "https://api.example.test/api/v1" });
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe("answers of the server that are not what the client expects", () => {
  it.each(calls)("%s answers a well-formed body", async (_name, body, run) => {
    answer(JSON.stringify(body));
    expect(await outcome(run)).toHaveProperty("value");
  });

  it.each(calls)("%s gives an AsqavError or a result for every changed body", async (_name, body, run) => {
    const raw: string[] = [];
    for (const other of changed(body)) {
      answer(JSON.stringify(other));
      const got = await outcome(run);
      if (got instanceof Error && !(got instanceof AsqavError)) raw.push(`${JSON.stringify(other)}: ${got}`);
    }
    expect(raw).toEqual([]);
  });

  it.each(calls.filter(([name]) => name !== "listSessions"))("%s refuses a body that is not JSON", async (_name, _body, run) => {
    answer("<html>gateway</html>");
    expect(await outcome(run)).toBeInstanceOf(AsqavResponseError);
  });

  it.each([
    ["verifySignature", () => verifySignature("sig_1")],
    ["verify", () => verify("sig_1")],
  ])("%s refuses a verdict that is no boolean", async (_name, run) => {
    for (const verified of ["false", "true", 1, null, {}]) {
      answer(JSON.stringify({ ...verifyBody, verified }));
      expect(await outcome(run)).toBeInstanceOf(AsqavResponseError);
    }
  });

  it("does not read a signature verdict from truthiness", () => {
    const verificationDetail = { signatureValid: "false" as unknown as boolean, validationLabel: "anchor_pending" };
    expect(_signatureValid({ verified: false, verificationDetail })).toBe(false);
    expect(_signatureValid({ verified: false, verificationDetail: { ...verificationDetail, signatureValid: true } })).toBe(true);
  });

  it.each([
    ["no members", {}],
    ["no suspended", { revoked: false }],
    ["no revoked", { suspended: false }],
    ["revoked as text", { revoked: "true", suspended: false }],
    ["suspended as null", { revoked: false, suspended: null }],
  ])("preflight does not clear an agent on a status with %s", async (_name, status) => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) =>
      Response.json(String(input).endsWith("/status") ? status : []));
    expect(await agent().preflight("data:read")).toMatchObject({ cleared: false, checksComplete: false });
  });

  it("a session answer without an id leaves no session open", async () => {
    const one = agent();
    answer(JSON.stringify({ ...sessionBody, session_id: undefined }));
    await expect(one.startSession()).rejects.toBeInstanceOf(AsqavResponseError);
    await expect(one.endSession()).rejects.toThrow("No active session");
  });

  it.each([
    [{ detail: { message: { toString: 1 } } }, "[object Object]"],
    [{ detail: "refused", code: { toString: 1 } }, "refused ([object Object])"],
    [{ detail: [{ loc: [], msg: "bad" }] }, "?: bad"],
    [{ detail: [{ loc: ["body", { toString: 1 }], msg: { toString: 1 } }] }, "[object Object]: [object Object]"],
    [{ detail: [{ loc: ["body", "name"], msg: "bad" }] }, "name: bad"],
  ])("names the reason of the error body %j", (body, text) => {
    expect(_errorMessage(400, JSON.stringify(body))).toBe(text);
  });
});
