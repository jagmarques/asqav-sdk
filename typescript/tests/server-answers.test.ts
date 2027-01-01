import dns from "node:dns";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import net from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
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
  request,
  verify,
  verifySignature,
} from "../src/index.js";
import { runCli } from "../src/cli.js";

const agentBody = {
  agent_id: "agt_1", name: "test", public_key: "pk", key_id: "kid", algorithm: "ml-dsa-65",
  capabilities: [], created_at: "2026-01-01T00:00:00Z",
};
const signBody = {
  signature: "s", signature_id: "sig_1", action_id: "act_1", timestamp: "2026-01-01T00:00:00Z",
  verification_url: "https://stub.invalid/verify/sig_1",
  co_signatures: [{ agent_id: "agt_2", signature: "s2", signed_at: "2026-01-01T00:00:00Z" }],
};
const sessionBody = { session_id: "ses_1", agent_id: "agt_1", status: "active", started_at: "2026-01-01T00:00:00Z" };
const verifyBody = {
  signature_id: "sig_1", agent_id: "agt_1", algorithm: "ml-dsa-65", signed_at: "2026-01-01T00:00:00Z",
  verified: true, verification_url: "https://stub.invalid/verify/sig_1",
  verification_detail: {
    signer_key_match: true, signature_valid: true, algorithm_match: true, agent_active: true, validation_label: "valid",
  },
  execution_evidence: { present: true, label: "digest_present" },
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
  ["fetchJwks", { keys: [] }, () => fetchJwks("https://stub.invalid/jwks.json")],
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

function refuseNetwork(): never {
  throw new Error("the test reached for the network");
}

beforeEach(() => {
  vi.spyOn(net.Socket.prototype, "connect").mockImplementation(refuseNetwork);
  vi.spyOn(dns, "lookup").mockImplementation(refuseNetwork as never);
  _resetForTests();
  init({ apiKey: "sk_test", baseUrl: "https://stub.invalid/api/v1" });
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

  it.each(calls)("%s refuses a body that is not JSON", async (_name, _body, run) => {
    answer("<html>gateway</html>");
    expect(await outcome(run)).toBeInstanceOf(AsqavResponseError);
  });

  it.each([
    ["verifySignature", () => verifySignature("sig_1")],
    ["verify", () => verify("sig_1")],
  ])("NEGCTL %s refuses a verdict that is no boolean", async (_name, run) => {
    for (const verified of ["false", "true", 1, null, {}]) {
      answer(JSON.stringify({ ...verifyBody, verified }));
      expect(await outcome(run)).toBeInstanceOf(AsqavResponseError);
    }
  });

  it.each([
    ["verifySignature", () => verifySignature("sig_1")],
    ["verify", () => verify("sig_1")],
  ])("NEGCTL %s refuses an answer about another signature", async (_name, run) => {
    answer(JSON.stringify({ ...verifyBody, signature_id: "sig_2" }));
    const error = await outcome(run);
    expect(error).toBeInstanceOf(AsqavResponseError);
    expect(String(error)).toContain('asked for signature "sig_1", got "sig_2"');
  });

  it.each(["agents list", "whoami"])("NEGCTL %s reads no agents only from a list", async (line) => {
    vi.stubEnv("ASQAV_API_KEY", "sk_stub");
    vi.spyOn(process, "exit").mockImplementation((code) => {
      throw new Error(`exit ${code}`);
    });
    vi.spyOn(process.stderr, "write").mockReturnValue(true);
    const written = vi.spyOn(process.stdout, "write").mockReturnValue(true);
    try {
      const run = line.split(" ");
      for (const body of ["{}", '{"agents":null}', '{"detail":"x"}', "null"]) {
        answer(body);
        await expect(runCli(run), body).rejects.toThrow("exit 1");
      }
      expect(written.mock.calls.join("")).not.toMatch(/No agents found|Key valid/);
      answer('{"agents":[]}');
      await runCli(run);
      expect(written.mock.calls.join("")).toMatch(/No agents found|0 agent/);
    } finally {
      vi.unstubAllEnvs();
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
    ["revoked with malformed suspended", { revoked: true, suspended: "x" }],
    ["suspended with malformed revoked", { revoked: "true", suspended: true }],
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

  const noBoolean = ["false", "true", "", 1, 0, [0], {}];
  const detail = (field: string, value: unknown) => ({
    ...verifyBody, verification_detail: { ...verifyBody.verification_detail, [field]: value },
  });
  const evidence = (field: string, value: unknown) => ({
    ...verifyBody, execution_evidence: { ...verifyBody.execution_evidence, [field]: value },
  });
  const signed = (field: string, value: unknown) => ({ ...signBody, [field]: value });
  const readBack = () => verifySignature("sig_1");
  const sign = () => agent().sign({ actionType: "api:call" });
  const fields: Array<[string, (field: string, value: unknown) => unknown, () => Promise<unknown>, unknown[]]> = [
    ...["signer_key_match", "signature_valid", "algorithm_match", "agent_active"].map(
      (f) => [f, detail, readBack, [null, undefined]] as never),
    ...["chain_valid", "anchor_valid_ots", "anchor_valid_rfc3161", "policy_digest_resolved", "duplicate_emission_candidate"].map(
      (f) => [f, detail, readBack, []] as never),
    ...["signature_valid", "anchor_valid_ots", "anchor_valid_rfc3161"].map((f) => [f, detail, () => verify("sig_1"), []] as never),
    ["present", evidence, readBack, [null, undefined]],
    ["result_bound", evidence, readBack, []],
    ["none_by_design", evidence, readBack, []],
    ["user_intent_verified", signed, sign, []],
    ["compliance_mode", signed, sign, []],
    ["user_intent_verified", signed, () => agent().countersign("sig_1"), []],
  ];
  it.each(fields)("%s is an exact boolean or refused", async (field, body, run, alsoRefused) => {
    const passed: unknown[] = [];
    for (const value of [...noBoolean, ...alsoRefused]) {
      answer(JSON.stringify(body(field, value)));
      if (!((await outcome(run)) instanceof AsqavResponseError)) passed.push(value ?? "absent");
    }
    expect(passed).toEqual([]);
    for (const value of alsoRefused.length ? [true, false] : [true, false, null, undefined]) {
      answer(JSON.stringify(body(field, value)));
      expect(await outcome(run)).toHaveProperty("value");
    }
  });

  it.each(["anchor_pending", "valid_commitment_not_rederivable"])("a signature under %s is valid only on an exact true", (validationLabel) => {
    const valid = (value: unknown) =>
      _signatureValid({ verified: false, verificationDetail: { signatureValid: value as boolean, validationLabel } });
    expect([...noBoolean, null, undefined, false].filter(valid)).toEqual([]);
    expect(valid(true)).toBe(true);
  });

  const policy = { name: "p", is_active: true, action_pattern: "other:*", action: "block" };
  const preflight = async (row: unknown) => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async (input) =>
      Response.json(String(input).endsWith("/status") ? { revoked: false, suspended: false } : [row]));
    return agent().preflight("data:read");
  };

  it.each([
    {}, null, "x", [],
    ...["is_active", "action_pattern", "action"].map((gone) => ({ ...policy, [gone]: undefined })),
    ...[...noBoolean, null].map((is_active) => ({ ...policy, is_active })),
    ...["", " ", null, 1, ["*"]].map((action_pattern) => ({ ...policy, action_pattern })),
    ...["", "BLOCK", "log", null, 1, ["block"]].map((action) => ({ ...policy, action })),
  ].map((row) => [row]))("preflight does not clear on the malformed policy %j", async (row) => {
    expect(await preflight(row)).toMatchObject({ cleared: false, checksComplete: false });
  });

  it.each([
    [{}, true],
    [{ action_pattern: "*" }, false],
    [{ action_pattern: "*", action: "block_and_alert" }, false],
    [{ action_pattern: "*", action: "alert" }, true],
    [{ action_pattern: "*", action: "suspend_agent" }, true],
    [{ action_pattern: "*", is_active: false }, true],
  ])("preflight follows the complete policy %j", async (change, cleared) => {
    expect(await preflight({ ...policy, ...change })).toMatchObject({ cleared, policyAllowed: cleared, checksComplete: true });
  });

  it.each([
    ...[...noBoolean, null, undefined, false].map((value) => [value, "INVALID", 1] as const),
    [true, "VALID", undefined] as const,
  ])("audit-pack verify with the verdict %j prints %s", async (value, verdict, code) => {
    const dir = mkdtempSync(join(tmpdir(), "asqav-bundle-"));
    try {
      const bundle = join(dir, "bundle.json");
      writeFileSync(bundle, "{}");
      vi.stubEnv("ASQAV_API_KEY", "sk_stub");
      const exit = vi.spyOn(process, "exit").mockImplementation((() => undefined) as never);
      const written = vi.spyOn(process.stdout, "write").mockReturnValue(true);
      answer(JSON.stringify({ bundle_signature_valid: value, per_receipt: [{ record_id: "r_9", signature_valid: value }] }));
      await runCli(["audit-pack", "verify", bundle]);
      const text = written.mock.calls.join("");
      expect(text).toContain(`bundle signature: ${verdict}\n`);
      expect(text.includes("- r_9")).toBe(verdict === "INVALID");
      expect(exit.mock.calls[0]?.[0]).toBe(code);
    } finally {
      vi.unstubAllEnvs();
      rmSync(dir, { recursive: true });
    }
  });
});

describe("session responses", () => {
  it("keeps the requested session id when ending a session", async () => {
    const one = agent();
    answer(JSON.stringify(sessionBody));
    await one.startSession();
    answer(JSON.stringify({ ...sessionBody, session_id: false }));
    await expect(one.endSession()).rejects.toBeInstanceOf(AsqavResponseError);
    answer(JSON.stringify({ ...sessionBody, session_id: "different" }));
    await expect(one.endSession()).resolves.toMatchObject({ sessionId: "ses_1" });
  });

  const calls: Array<[string, () => Promise<unknown>]> = [
    ["listSessions", () => listSessions()],
    ["startSession", () => agent().startSession()],
    ["request", () => request("GET", "/sessions/")],
  ];

  it.each(calls)("%s refuses a body that is not JSON", async (_name, run) => {
    answer("<html>gateway</html>");
    await expect(run()).rejects.toBeInstanceOf(AsqavResponseError);
  });

  it("NEGCTL never converts a malformed session response into an empty list", async () => {
    for (const text of ["<html>gateway</html>", "[{", "null"]) {
      answer(text);
      await expect(listSessions()).rejects.toBeInstanceOf(AsqavResponseError);
    }
    answer("[]");
    await expect(listSessions()).resolves.toEqual([]);
  });

  const malformed = [null, undefined, {}, true, 1, "sessions", [null], [sessionBody, {}]];
  it.each(malformed.map((body) => ({ body })))(
    "listSessions refuses the malformed list %j", async ({ body }) => {
      // The body is handed over as it is, undefined included
      vi.spyOn(globalThis, "fetch").mockResolvedValue(
        Object.assign(new Response(), { json: async () => body }),
      );
      await expect(listSessions()).rejects.toBeInstanceOf(AsqavResponseError);
    },
  );

  it.each(["[]", "204"])("listSessions accepts the empty response %s", async (body) => {
    vi.spyOn(globalThis, "fetch").mockImplementation(async () =>
      body === "204" ? new Response(null, { status: 204 }) : Response.json([]));
    await expect(listSessions()).resolves.toEqual([]);
  });

  const sessionChanges: Record<string, unknown>[] = [
    ...["session_id", "agent_id", "status", "started_at"].flatMap((key) =>
      [null, undefined, 1, false, {}, []].map((value) => ({ [key]: value }))),
    ...[1, false, {}, []].map((ended_at) => ({ ended_at })),
  ];

  it.each(sessionChanges)("session start and list refuse wrong fields %j", async (change) => {
    const one = agent();
    const body = { ...sessionBody, ...change };
    answer(JSON.stringify(body));
    await expect(one.startSession()).rejects.toBeInstanceOf(AsqavResponseError);
    await expect(one.endSession()).rejects.toThrow("No active session");
    answer(JSON.stringify([body]));
    await expect(listSessions()).rejects.toBeInstanceOf(AsqavResponseError);
  });

  it.each(sessionChanges.filter((change) => change.session_id !== undefined
    || !Object.hasOwn(change, "session_id")))(
    "a malformed end %j keeps the session available for retry", async (change) => {
      const one = agent();
      answer(JSON.stringify(sessionBody));
      await one.startSession();
      answer(JSON.stringify({ ...sessionBody, ...change }));
      await expect(one.endSession()).rejects.toBeInstanceOf(AsqavResponseError);
      answer(JSON.stringify({ ...sessionBody, status: "completed", session_id: undefined, ended_at: null }));
      await expect(one.endSession()).resolves.toMatchObject({ sessionId: "ses_1", endedAt: null });
      expect(vi.mocked(fetch).mock.calls.at(-1)).toMatchObject([
        "https://stub.invalid/api/v1/sessions/ses_1", { method: "PATCH", body: '{"status":"completed"}' },
      ]);
      await expect(one.endSession()).rejects.toThrow("No active session");
    },
  );

  it.each(["<html>gateway</html>", "null", "undefined"])(
    "a malformed end body %s preserves the active session", async (body) => {
      const one = agent();
      answer(JSON.stringify(sessionBody));
      await one.startSession();
      answer(body);
      await expect(one.endSession()).rejects.toBeInstanceOf(AsqavResponseError);
      answer(JSON.stringify({ ...sessionBody, session_id: undefined, ended_at: null }));
      await expect(one.endSession()).resolves.toMatchObject({ sessionId: "ses_1" });
    },
  );

  it("a malformed second start preserves the first session", async () => {
    const one = agent();
    answer(JSON.stringify(sessionBody));
    await one.startSession();
    answer(JSON.stringify({ ...sessionBody, session_id: "ses_2", started_at: false }));
    await expect(one.startSession()).rejects.toBeInstanceOf(AsqavResponseError);
    answer(JSON.stringify({ ...sessionBody, session_id: undefined }));
    await expect(one.endSession()).resolves.toMatchObject({ sessionId: "ses_1" });
    expect(vi.mocked(fetch).mock.calls.at(-1)?.[0]).toBe("https://stub.invalid/api/v1/sessions/ses_1");
  });

  it.each([undefined, null, "2026-01-01T01:00:00Z"])(
    "sessions accept the ended_at value %j", async (ended_at) => {
      const one = agent();
      answer(JSON.stringify({ ...sessionBody, ended_at }));
      await expect(one.startSession()).resolves.toMatchObject({ sessionId: "ses_1", endedAt: ended_at });
      await expect(listSessions()).rejects.toBeInstanceOf(AsqavResponseError);
      answer(JSON.stringify([{ ...sessionBody, ended_at }]));
      await expect(listSessions()).resolves.toMatchObject([{ endedAt: ended_at }]);
      answer(JSON.stringify({ ...sessionBody, ended_at, session_id: undefined }));
      await expect(one.endSession()).resolves.toMatchObject({ sessionId: "ses_1", endedAt: ended_at });
    },
  );
});
