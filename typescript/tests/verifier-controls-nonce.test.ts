// Criterion 435: closed controls_evaluated key set, duplicate-nonce replay flag
import { type KeyObject, generateKeyPairSync, sign } from "node:crypto";
import { describe, expect, it } from "vitest";

import { AsqavNativeAdapter } from "../src/verifier/adapters/asqavNative.js";
import { asqavJcs } from "../src/verifier/canonical.js";
import {
  MAX_NONCE_INDEX_ENTRIES,
  MAX_NONCE_LENGTH,
  checkNonce,
  checkStructure,
} from "../src/verifier/vrShim.js";

function basePayload(): Record<string, unknown> {
  return {
    type: "protectmcp:decision",
    v: 1,
    mode: "payload",
    issued_at: "2026-06-01T19:26:44Z",
    issuer_id: "org-1",
    action_ref: "sha256:" + "8".repeat(64),
    payload_digest: { hash: "8".repeat(64), size: 1 },
    policy_digest: "sha256:" + "3".repeat(64),
    previousReceiptHash: "0".repeat(64),
    decision: "allow",
  };
}

const OTHER_ACTION = "sha256:" + "9".repeat(64);
const privateKeys = new Map<string, KeyObject>();

function published(kid: string, members: Record<string, unknown> = {}): Record<string, unknown> {
  const { publicKey, privateKey } = generateKeyPairSync("ed25519");
  privateKeys.set(kid, privateKey);
  const raw = publicKey.export({ format: "der", type: "spki" }).subarray(-32);
  return { kid, issuer_id: "org-1", alg: "Ed25519", status: "active", public_key: raw.toString("base64"), ...members };
}

const jwks = {
  keys: [
    published("own"),
    published("foreign", { issuer_id: "org-2" }),
    published("leaked", { status: "compromised" }),
    published("revoked", { status: "revoked", revoked_at: "2026-08-01T00:00:00Z" }),
  ],
};

/** A receipt over one shared nonce, signed by the directory key kid. */
function receipt(claims: Record<string, unknown> = {}, kid = "own") {
  const payload: Record<string, unknown> = { ...basePayload(), nonce: "ab".repeat(12), ...claims };
  const sig = sign(null, Buffer.from(asqavJcs(payload)), privateKeys.get(kid)!).toString("base64");
  return { payload, signature: { alg: "Ed25519", kid, sig }, anchors: [] };
}

describe("checkStructure enforces the controls_evaluated closed key set", () => {
  it("rejects a key outside the closed set", () => {
    const payload = { ...basePayload(), controls_evaluated: { bogus: {} } };
    const [res, note] = checkStructure(payload);
    expect(res).toBe("FAIL");
    expect(note).toContain("bogus");
    expect(note).toContain("false_control_attestation_guard");
  });

  it("requires quorum fired=true and a bare 64-hex attestation_hash", () => {
    const ok = {
      ...basePayload(),
      controls_evaluated: { quorum: { fired: true, attestation_hash: "e".repeat(64) } },
    };
    expect(checkStructure(ok)[0]).toBe("PASS");
    const prefixed = {
      ...basePayload(),
      controls_evaluated: {
        quorum: { fired: true, attestation_hash: "sha256:" + "e".repeat(64) },
      },
    };
    expect(checkStructure(prefixed)[0]).toBe("FAIL");
    const notFired = {
      ...basePayload(),
      controls_evaluated: { quorum: { fired: false, attestation_hash: "e".repeat(64) } },
    };
    expect(checkStructure(notFired)[0]).toBe("FAIL");
  });

  it("requires policy evaluated=true and a real matched_count >= 1", () => {
    const ok = {
      ...basePayload(),
      controls_evaluated: { policy: { evaluated: true, matched_count: 1 } },
    };
    expect(checkStructure(ok)[0]).toBe("PASS");
    const zero = {
      ...basePayload(),
      controls_evaluated: { policy: { evaluated: true, matched_count: 0 } },
    };
    expect(checkStructure(zero)[0]).toBe("FAIL");
    const boolCount = {
      ...basePayload(),
      controls_evaluated: { policy: { evaluated: true, matched_count: true } },
    };
    expect(checkStructure(boolCount)[0]).toBe("FAIL");
  });
});

describe("checkNonce replay-candidate axis", () => {
  it("passes a receipt declaring no nonce", () => {
    const [res, note] = checkNonce(basePayload());
    expect(res).toBe("PASS");
    expect(note).toContain("no nonce");
  });

  it("documents the cloud passthrough when no index is held", () => {
    const [res, note] = checkNonce({ ...basePayload(), nonce: "ab".repeat(12) });
    expect(res).toBe("PASS");
    expect(note).toContain("duplicate_emission_candidate");
  });

  it("flags a duplicate nonce under the same issuer via a shared index", () => {
    const seen = new Set<string>();
    const payload = { ...basePayload(), nonce: "ab".repeat(12) };
    expect(checkNonce(payload, seen)[0]).toBe("PASS");
    const other = { ...basePayload(), nonce: "ab".repeat(12), action_ref: "sha256:" + "9".repeat(64) };
    const [res, note] = checkNonce(other, seen);
    expect(res).toBe("FAIL");
    expect(note).toContain("replay candidate");
  });

  it("re-verifying the identical receipt is not a duplicate", () => {
    const seen = new Set<string>();
    const payload = { ...basePayload(), nonce: "ab".repeat(12) };
    expect(checkNonce(payload, seen)[0]).toBe("PASS");
    const [res, note] = checkNonce(payload, seen);
    expect(res).toBe("PASS");
    expect(note).toContain("not a duplicate emission");
  });

  it("same nonce under another issuer is not a duplicate", () => {
    const seen = new Set<string>();
    const a = { ...basePayload(), nonce: "cd".repeat(12) };
    const b = { ...basePayload(), nonce: "cd".repeat(12), issuer_id: "org-2" };
    expect(checkNonce(a, seen)[0]).toBe("PASS");
    expect(checkNonce(b, seen)[0]).toBe("PASS");
  });

  it.each([
    ["a numeric nonce", { nonce: 7 }, "nonce is not a string"],
    ["a null issuer_id", { issuer_id: null }, "issuer_id is not a string"],
    ["a 257-char nonce", { nonce: "n".repeat(MAX_NONCE_LENGTH + 1) }, "chars"],
    ["a 257-char issuer_id", { issuer_id: "i".repeat(MAX_NONCE_LENGTH + 1) }, "chars"],
  ])("refuses %s with or without an index", (_name, claims, named) => {
    const seen = new Set<string>();
    const payload = { ...basePayload(), nonce: "n", ...claims };
    const [res, note] = checkNonce(payload, seen);
    expect(res).toBe("FAIL");
    expect(note).toContain(named);
    expect(seen.size).toBe(0);
    expect(checkNonce(payload)[0]).toBe("FAIL");
  });

  it("records a nonce of exactly the cap, counted in code points", () => {
    const seen = new Set<string>();
    const nonce = "\u{1F600}".repeat(MAX_NONCE_LENGTH);
    expect(checkNonce({ ...basePayload(), nonce }, seen)[0]).toBe("PASS");
    expect(seen.size).toBe(2);
  });

  it("refuses a new pair when the index is full and keeps every entry", () => {
    const seen = new Set<string>();
    const nth = (nonce: string, claims = {}) => ({ ...basePayload(), nonce, ...claims });
    // Each recorded receipt takes two entries
    for (let i = 0; i < MAX_NONCE_INDEX_ENTRIES / 2; i++) checkNonce(nth(`n${i}`), seen);
    const full = [...seen];
    expect(full.length).toBe(MAX_NONCE_INDEX_ENTRIES);
    expect(checkNonce(nth("fresh"), seen)).toEqual(["FAIL", "seen-nonce index full, replay not checkable"]);
    expect([...seen]).toEqual(full);
    expect(checkNonce(nth("n0", { action_ref: OTHER_ACTION }), seen)[0]).toBe("FAIL");
    expect(checkNonce(nth("n0"), seen)[0]).toBe("PASS");
  });
});

describe("AsqavNativeAdapter carries the nonce axis", () => {
  const nonceRows = (...receipts: Record<string, unknown>[]) => {
    const adapter = new AsqavNativeAdapter();
    return receipts.map((doc) => adapter.extraAxes(doc, jwks).find(([name]) => name === "nonce")!);
  };
  const results = (...receipts: Record<string, unknown>[]) => nonceRows(...receipts).map((row) => row[1]);
  const other = receipt({ action_ref: OTHER_ACTION });

  it("flags a duplicate nonce across different receipts through its shared index", () => {
    expect(results(receipt(), other)).toEqual(["PASS", "FAIL"]);
  });

  it("re-verifying the identical receipt is not a duplicate", () => {
    // NEGCTL: the third receipt FAILs, so the first one did claim the nonce
    expect(results(receipt(), receipt(), other)).toEqual(["PASS", "PASS", "FAIL"]);
  });

  const altered = receipt();
  altered.payload.action_ref = OTHER_ACTION;
  it.each([
    ["altered after signing", altered],
    ["signed by another issuer", receipt({ action_ref: OTHER_ACTION }, "foreign")],
    ["signed by a leaked key", receipt({ action_ref: OTHER_ACTION }, "leaked")],
    ["signed by a revoked key", receipt({ action_ref: OTHER_ACTION }, "revoked")],
    ["bound to another key", receipt({ action_ref: OTHER_ACTION, key_thumbprint: "sha256:none" })],
  ])("a receipt %s leaves the nonce free", (_name, unproven) => {
    expect(nonceRows(unproven)[0][2]).toContain("not recorded");
    // NEGCTL: the genuine receipt did claim it, so a second use is a replay
    expect(results(unproven, receipt(), other)).toEqual(["PASS", "PASS", "FAIL"]);
  });

  it("NEGCTL: still compares a receipt that may not claim the nonce", () => {
    expect(results(receipt(), receipt({ action_ref: OTHER_ACTION }, "revoked"))).toEqual(["PASS", "FAIL"]);
  });

  it("rejects an unknown controls_evaluated key in the schema axis", () => {
    const [res, note] = new AsqavNativeAdapter().schema(receipt({ controls_evaluated: { bogus: {} } }));
    expect(res).toBe("FAIL");
    expect(note).toContain("bogus");
  });
});
