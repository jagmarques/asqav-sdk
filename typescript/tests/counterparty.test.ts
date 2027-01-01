// Counterparty acknowledgment binding: envelope_hash stability, default vs
// explicit receipt_ref, each binding label; stability matches Python

import { createHash } from "node:crypto";
import { describe, expect, it } from "vitest";

import { canonicalJson } from "../src/jcs.js";
import {
  ACKNOWLEDGMENT_RECEIPT_TYPE,
  RECEIPT_TYPE_NAMESPACE,
} from "../src/index.js";
import {
  PROFILE_VERSION,
  computeCounterpartyBinding,
  computeEnvelopeHash,
  termsDigestOf,
  verifyCounterpartyBinding,
  type CounterpartyBinding,
} from "../src/counterparty.js";
import { parseJsonPreservingFloats } from "../src/verifier/canonical.js";
import { checkCounterpartyBinding } from "../src/verifier/vrShim.js";

function origEnvelope(): Record<string, unknown> {
  return {
    payload: {
      v: 1,
      action_id: "act_abc",
      agent_id: "agt_A",
      org_id: "org_1",
      type: "protectmcp:decision",
      issuer_id: "00000000000000000010",
      action_ref: `sha256:${"a".repeat(64)}`,
      payload_digest: { hash: `sha256:${"b".repeat(64)}`, size: 7 },
      policy_digest: `sha256:${"c".repeat(64)}`,
      previousReceiptHash: "0".repeat(64),
      issued_at: "2026-05-11T00:00:00Z",
      decision: "allow",
      mode: "payload",
      action_type: "api:call",
      context: { model: "gpt-4" },
      timestamp: "2026-05-11T00:00:00Z",
    },
    signature: { alg: "ml-dsa-65", kid: "kid-A", sig: "AAAA" },
    anchors: [],
  };
}

function ackEnvelope(
  orig: Record<string, unknown>,
  opts: { expectAckFrom?: string; ackKid?: string } = {},
): Record<string, unknown> {
  const binding = computeCounterpartyBinding(orig, {
    expectAckFrom: opts.expectAckFrom,
  });
  const ackPayload = orig.payload as Record<string, unknown>;
  return {
    payload: {
      v: 1,
      type: ACKNOWLEDGMENT_RECEIPT_TYPE,
      issuer_id: "00000000000000000020",
      action_ref: ackPayload.action_ref,
      payload_digest: { hash: `sha256:${"d".repeat(64)}`, size: 0 },
      policy_digest: `sha256:${"e".repeat(64)}`,
      previousReceiptHash: "0".repeat(64),
      issued_at: "2026-05-11T00:00:01Z",
      decision: "allow",
      counterparty_binding: binding,
    },
    signature: { alg: "ml-dsa-65", kid: opts.ackKid ?? "kid-B", sig: "BBBB" },
    anchors: [],
  };
}

describe("computeEnvelopeHash", () => {
  it("returns base64 SHA-256 of the JCS bytes", () => {
    const env = origEnvelope();
    const expected = createHash("sha256")
      .update(canonicalJson({ payload: env.payload, signature: env.signature }))
      .digest("base64");
    expect(computeEnvelopeHash(env)).toBe(expected);
  });
});

describe("computeCounterpartyBinding", () => {
  it("defaults receipt_ref to payload.action_id", () => {
    const binding = computeCounterpartyBinding(origEnvelope());
    expect(binding.receipt_ref).toBe("act_abc");
    expect(binding.expect_ack_from).toBeUndefined();
    expect(binding.transport_label).toBeUndefined();
  });

  it("honors explicit receipt_ref, expect_ack_from, and transport_label", () => {
    const binding = computeCounterpartyBinding(origEnvelope(), {
      receiptRef: "asqav-receipt://org/1/agent_A/seq/42",
      expectAckFrom: "kid-B",
      transportLabel: "mcp",
    });
    expect(binding.receipt_ref).toBe("asqav-receipt://org/1/agent_A/seq/42");
    expect(binding.expect_ack_from).toBe("kid-B");
    expect(binding.transport_label).toBe("mcp");
  });

  it("throws when no receipt_ref and no action_id is resolvable", () => {
    expect(() =>
      computeCounterpartyBinding({ payload: { foo: "bar" } }),
    ).toThrow(/receipt_ref is required/);
  });
});

describe("verifyCounterpartyBinding", () => {
  it("returns matches on the honest pair", () => {
    const orig = origEnvelope();
    const ack = ackEnvelope(orig);
    const outcome = verifyCounterpartyBinding(ack, orig);
    expect(outcome.valid).toBe(true);
    expect(outcome.label).toBe("matches");
  });

  it("flags mismatch when the originating envelope is tampered", () => {
    const orig = origEnvelope();
    const ack = ackEnvelope(orig);
    const tampered = origEnvelope();
    (tampered.payload as Record<string, unknown>).context = { model: "gpt-5" };
    const outcome = verifyCounterpartyBinding(ack, tampered);
    expect(outcome.valid).toBe(false);
    expect(outcome.label).toBe("mismatch");
  });

  it("flags kid_mismatch when expect_ack_from disagrees with signature.kid", () => {
    const orig = origEnvelope();
    const ack = ackEnvelope(orig, { expectAckFrom: "kid-B", ackKid: "kid-attacker" });
    const outcome = verifyCounterpartyBinding(ack, orig);
    expect(outcome.valid).toBe(false);
    expect(outcome.label).toBe("kid_mismatch");
    expect(outcome.kidMatches).toBe(false);
  });

  it("returns not applicable when no counterparty_binding is present", () => {
    const orig = origEnvelope();
    const ack = { payload: { ...(orig.payload as object) }, signature: { kid: "x" } };
    const outcome = verifyCounterpartyBinding(ack, orig);
    expect(outcome.valid).toBeNull();
    expect(outcome.label).toBeNull();
  });
});

describe("namespace", () => {
  it("includes protectmcp:acknowledgment", () => {
    expect((RECEIPT_TYPE_NAMESPACE as readonly string[]).includes(ACKNOWLEDGMENT_RECEIPT_TYPE)).toBe(true);
  });
});

describe("cross-sdk byte-stability", () => {
  it("pins envelope_hash for a frozen JCS input", () => {
    const env = origEnvelope();
    const binding: CounterpartyBinding = computeCounterpartyBinding(env);
    const recomputed = createHash("sha256")
      .update(canonicalJson({ payload: env.payload, signature: env.signature }))
      .digest("base64");
    expect(binding.envelope_hash).toBe(recomputed);
  });
});

describe("profiled bilateral binding", () => {
  const terms = { scope: "invoice:42", amount: 100, currency: "EUR" };

  it("emits profile_version and a recomputable terms_digest", () => {
    const binding = computeCounterpartyBinding(origEnvelope(), {
      profileVersion: PROFILE_VERSION,
      terms,
    });
    const expected = createHash("sha256").update(canonicalJson(terms)).digest("base64");
    expect(binding.profile_version).toBe(PROFILE_VERSION);
    expect(binding.terms).toEqual(terms);
    expect(binding.terms_digest).toBe(expected);
    expect(termsDigestOf(terms)).toBe(expected);
  });

  it("refuses an unimplemented profile version at construction", () => {
    expect(() =>
      computeCounterpartyBinding(origEnvelope(), { profileVersion: "9.9" }),
    ).toThrow(/counterparty_profile_unsupported/);
  });

  it("verifies a self-consistent profiled binding", () => {
    const orig = origEnvelope();
    const binding = computeCounterpartyBinding(orig, {
      profileVersion: PROFILE_VERSION,
      terms,
    });
    const ack = {
      payload: { v: 1, type: ACKNOWLEDGMENT_RECEIPT_TYPE, counterparty_binding: binding },
      signature: { alg: "ml-dsa-65", kid: "kid-B", sig: "BBBB" },
    };
    const outcome = verifyCounterpartyBinding(ack, orig);
    expect(outcome.valid).toBe(true);
    expect(outcome.label).toBe("matches");
  });

  it("refuses an unknown profile version instead of downgrading", () => {
    const orig = origEnvelope();
    const binding = { ...computeCounterpartyBinding(orig), profile_version: "9.9" };
    const outcome = verifyCounterpartyBinding(
      { payload: { counterparty_binding: binding }, signature: { kid: "kid-B" } },
      orig,
    );
    expect(outcome.valid).toBeNull();
    expect(outcome.label).toBe("profile_unsupported");
  });

  it("refuses terms whose digest does not recompute", () => {
    const orig = origEnvelope();
    const binding = computeCounterpartyBinding(orig, {
      profileVersion: PROFILE_VERSION,
      terms,
    });
    const tampered = { ...binding, terms: { ...terms, amount: 101 } };
    const outcome = verifyCounterpartyBinding(
      { payload: { counterparty_binding: tampered }, signature: { kid: "kid-B" } },
      orig,
    );
    expect(outcome.valid).toBe(false);
    expect(outcome.label).toBe("malformed");
  });
});

describe("profile terms portability", () => {
  it("refuses a negative-zero term instead of hashing it two ways", () => {
    expect(() => termsDigestOf({ amount: -0 })).toThrow(/negative zero/);
    const orig = origEnvelope();
    const wire = { ...computeCounterpartyBinding(orig, { profileVersion: PROFILE_VERSION, terms: { amount: 1 } }) };
    wire.terms = { amount: -0 };
    wire.terms_digest = "AAAA";
    const outcome = verifyCounterpartyBinding(
      { payload: { counterparty_binding: wire }, signature: { kid: "kid-B" } },
      orig,
    );
    expect(outcome).toMatchObject({ valid: false, label: "malformed" });
  });

  it("refuses null terms rather than treating them as absent", () => {
    const orig = origEnvelope();
    const wire = {
      ...computeCounterpartyBinding(orig, { profileVersion: PROFILE_VERSION, terms: { amount: 1 } }),
    } as unknown as Record<string, unknown>;
    wire.terms = null;
    wire.terms_digest = null;
    const outcome = verifyCounterpartyBinding(
      { payload: { counterparty_binding: wire }, signature: { kid: "kid-B" } },
      orig,
    );
    expect(outcome).toMatchObject({ valid: false, label: "malformed" });
  });
});

describe("profile members read by the library and the offline verifier", () => {
  const orig = origEnvelope();
  const good: Record<string, unknown> = {
    ...computeCounterpartyBinding(orig, { profileVersion: PROFILE_VERSION, terms: { fee: "0.50" } }),
  };
  const digestOf = (jcs: string): string => createHash("sha256").update(jcs).digest("base64");
  const library = (payload: Record<string, unknown>) =>
    verifyCounterpartyBinding({ payload, signature: { kid: "kid-B" } }, orig);

  it("accepts the unchanged binding in both", () => {
    const payload = { counterparty_binding: good };
    expect(library(payload)).toMatchObject({ valid: true, label: "matches" });
    expect(checkCounterpartyBinding(payload, orig)[0]).toBe("PASS");
  });

  const { terms: _terms, ...noTerms } = good;
  const { terms_digest: _digest, ...noDigest } = good;
  const arrayTerms = { terms: ["0.50"], terms_digest: digestOf('["0.50"]') };

  it.each([
    ["an unsupported version", { ...good, profile_version: "0.2" },
      null, "profile_unsupported", "SKIPPED", "the signed profile version is unsupported"],
    ["an unknown member", { ...good, unexpected: true },
      false, "malformed", "FAIL", "a member this verifier does not implement"],
    ["a digest without terms", noTerms, false, "malformed", "FAIL", "must travel together"],
    ["terms without a digest", noDigest, false, "malformed", "FAIL", "must travel together"],
    ["array terms", { ...good, ...arrayTerms }, false, "malformed", "FAIL", "must travel together"],
    ["a negative zero term", { ...good, terms: { fee: -0 } },
      false, "malformed", "FAIL", "not canonically encodable"],
    ["a changed term", { ...good, terms: { fee: "0.51" } },
      false, "malformed", "FAIL", "counterparty_terms_mismatch"],
  ])("both refuse %s", (_name, binding, valid, label, state, note) => {
    const payload = { counterparty_binding: binding };
    expect(library(payload)).toMatchObject({ valid, label });
    const [result, reason] = checkCounterpartyBinding(payload, orig);
    expect(result, reason).toBe(state);
    expect(reason).toContain(note);
  });

  /** The binding as wire text, so a float literal in the terms stays a float */
  function parsed(termsText: string): Record<string, unknown> {
    const binding = { ...good, terms: "TERMS", terms_digest: digestOf(termsText) };
    const text = JSON.stringify({ counterparty_binding: binding }).replace('"TERMS"', termsText);
    return parseJsonPreservingFloats(text) as Record<string, unknown>;
  }

  it("both refuse a float as the terms, even with its own digest", () => {
    const payload = parsed("1.5");
    expect(library(payload)).toMatchObject({ valid: false, label: "malformed" });
    const [result, reason] = checkCounterpartyBinding(payload, orig);
    expect(result, reason).toBe("FAIL");
    expect(reason).toContain("must travel together");
    expect(() => termsDigestOf(parseJsonPreservingFloats("1.5"))).toThrow(/must be an object/);
  });

  it("both refuse a float as the whole binding", () => {
    const payload = parseJsonPreservingFloats('{"counterparty_binding":1.5}') as Record<string, unknown>;
    expect(library(payload)).toMatchObject({ valid: false, label: "malformed" });
    expect(checkCounterpartyBinding(payload, orig)).toEqual([
      "FAIL", "counterparty_binding is float, not an object",
    ]);
  });

  it("both accept terms that hold a float", () => {
    const payload = parsed('{"fee":1.5}');
    expect(library(payload)).toMatchObject({ valid: true, label: "matches" });
    expect(checkCounterpartyBinding(payload, orig)[0]).toBe("PASS");
  });
});
