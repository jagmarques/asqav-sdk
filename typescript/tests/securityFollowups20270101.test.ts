// Follow-up gates for the deep Strix findings on the TS surface

import { join, resolve } from "node:path";
import { describe, expect, it } from "vitest";

import { checkPeerReceipt } from "../src/acceptor.js";
import { normalizeContext } from "../src/schema.js";
import {
  ActaAdapter,
  AerfAdapter,
  AgentReceiptsAdapter,
  AuthproofAdapter,
  W3cVcAdapter,
} from "../src/verifier/index.js";
import { ADAPTERS } from "../src/verifier/index.js";
import { agreementOfTerms } from "../src/verifier/agreement.js";
import { AssessmentStore } from "../src/verifier/assessmentStore.js";
import { verify } from "../src/verifier/core.js";
import { keyProviderFor, loadJson } from "../src/verifier/runner.js";
import { parseIsoMs } from "../src/verifier/vrShim.js";

const CORPUS = resolve(__dirname, "..", "..", "verifier", "conformance-vectors");

function receiptOf(name: string): Record<string, unknown> {
  return loadJson(join(CORPUS, name, "receipt.json")) as Record<string, unknown>;
}

function withOwnProto(obj: Record<string, unknown>): Record<string, unknown> {
  Object.defineProperty(obj, "__proto__", {
    value: { polluted: true },
    enumerable: true,
    writable: true,
    configurable: true,
  });
  return obj;
}

describe("unsafe integers are refused before any axis runs", () => {
  it("refuses a parsed receipt holding an integer past 2**53", () => {
    const receipt = receiptOf("asqav-01-genesis-permit");
    const payload = receipt.payload as Record<string, unknown>;
    payload.extra = 9007199254740994;
    const result = verify(receipt, ADAPTERS);
    expect(result.verdict).toBe("unverified");
    expect(result.axes[0]?.note).toContain("outside +/-2**53");
  });

  // authproof has no profile range, so only the 2**53 bound is under test
  it("accepts 2**53 itself and proceeds to the signature axis", () => {
    const receipt = receiptOf("authproof-01-genesis-real-sdk");
    const result = verify({ ...receipt, extra: 9007199254740992 }, ADAPTERS);
    expect(result.axes.map((a) => a.axis)).toContain("signature");
    expect(result.axes.some((a) => a.note.includes("outside +/-2**53"))).toBe(false);
    const past = verify({ ...receipt, extra: 9007199254740994 }, ADAPTERS);
    expect(past.axes.map((a) => a.axis)).toEqual(["structure"]);
    expect(past.axes[0]?.note).toContain("outside +/-2**53");
  });
});

describe("calendar-impossible ISO stamps are refused", () => {
  for (const bad of ["2026-02-30T00:00:00Z", "2026-13-01T00:00:00Z", "0000-01-01T00:00:00Z", "2026-02-29T00:00:00Z"]) {
    it(`refuses ${bad}`, () => {
      expect(parseIsoMs(bad)).toBeNull();
    });
  }

  it("accepts a real leap day", () => {
    expect(parseIsoMs("2024-02-29T00:00:00Z")).not.toBeNull();
  });
});

describe("adapters keep an own __proto__ member in signing input", () => {
  const base = { "a": 1, "payload": { "a": 1 }, "signature": { "alg": "EdDSA", "kid": "k", "sig": "00" } };
  for (const [label, adapter, rawText] of [
    ["aerf", new AerfAdapter(), true],
    ["agentreceipts", new AgentReceiptsAdapter(), true],
    ["w3cVc", new W3cVcAdapter(), false],
    ["authproof", new AuthproofAdapter(), true],
  ] as const) {
    it(`${label} signing input carries "__proto__"`, () => {
      const withProto = withOwnProto({ ...base });
      const signed = Buffer.from(adapter.signingInput(withProto));
      const plain = Buffer.from(adapter.signingInput({ ...base }));
      // A dropped member makes the two bytes (or digests) identical
      expect(Buffer.compare(signed, plain)).not.toBe(0);
      if (rawText) expect(signed.toString("utf-8")).toContain('"__proto__"');
    });
  }
});

describe("w3cVc signs an own __proto__ member of the proof", () => {
  it("proof options carry it into the signing input", () => {
    const adapter = new W3cVcAdapter();
    const proof = { type: "DataIntegrityProof" };
    const signed = Buffer.from(adapter.signingInput({ a: 1, proof: withOwnProto({ ...proof }) }));
    const plain = Buffer.from(adapter.signingInput({ a: 1, proof }));
    expect(Buffer.compare(signed, plain)).not.toBe(0);
  });
});

describe("local hashes keep an own __proto__ member", () => {
  const withProto = () => JSON.parse('{"a":1,"__proto__":{"x":1}}') as Record<string, unknown>;

  it("agreement terms differing only by it hash apart", () => {
    const added = agreementOfTerms("agr", "1", withProto());
    const plain = agreementOfTerms("agr", "1", { a: 1 });
    expect(added.termsHash).not.toBe(plain.termsHash);
  });

  it("retained contexts differing only by it hash apart", () => {
    const entryHash = (context: Record<string, unknown>) =>
      new AssessmentStore().record("d".repeat(64), context, {}, "verified", null).entryHash;
    expect(entryHash(withProto())).not.toBe(entryHash({ a: 1 }));
  });
});

describe("normalizeContext keeps own __proto__ as a data member", () => {
  it("does not touch the prototype and sorts keys", () => {
    const ctx = JSON.parse('{"b":2,"__proto__":{"polluted":true},"a":1}');
    const out = normalizeContext(ctx);
    expect(out).toBeDefined();
    expect(Object.getPrototypeOf(out)).toBe(Object.prototype);
    expect(Object.prototype.hasOwnProperty.call(out, "__proto__")).toBe(true);
    expect(Object.keys(out as object)).toEqual(["__proto__", "a", "b"]);
    expect(({} as Record<string, unknown>).polluted).toBeUndefined();
  });
});

describe("ACTA rev-02 type and issuer_id rules", () => {
  const adapter = new ActaAdapter();
  const sig = { alg: "EdDSA", kid: "kid_1", sig: "00" };

  it("refuses a non-string type", () => {
    const [res, note] = adapter.schema({
      payload: { issued_at: "2026-01-01T00:00:00Z", type: 123, issuer_id: "kid_1" },
      signature: sig,
    });
    expect(res).toBe("FAIL");
    expect(note).toContain("type must be a non-empty namespaced string");
  });

  it("refuses type without issuer_id", () => {
    const [res, note] = adapter.schema({
      payload: { issued_at: "2026-01-01T00:00:00Z", type: "protectmcp:decision" },
      signature: sig,
    });
    expect(res).toBe("FAIL");
    expect(note).toContain("issuer_id");
  });

  it("still admits an upstream receipt carrying neither", () => {
    const [res] = adapter.schema({
      payload: { issued_at: "2026-01-01T00:00:00Z" },
      signature: sig,
    });
    expect(res).toBe("PASS");
  });
});

describe("acceptor refuses in-band signing keys and non-native expiry", () => {
  it("refuses a did:key receipt the verifier accepts", () => {
    const receipt = receiptOf("w3c-vc-08-didkey-happy-path");
    const result = verify(receipt, ADAPTERS);
    expect(result.verdict).toBe("verified");
    const got = checkPeerReceipt(receipt);
    expect(got.accepted).toBe(false);
    expect(got.rule).toBe("verifier");
    expect(got.firstFailingEdge).toBe("signing_key");
    expect(got.failureClass).toBe("unverifiable");
  });

  it("refuses an authproof receipt with an inline signerPublicKey", () => {
    const receipt = receiptOf("authproof-01-genesis-real-sdk");
    const result = verify(receipt, ADAPTERS);
    expect(result.verdict).toBe("verified");
    const got = checkPeerReceipt(receipt);
    expect(got.accepted).toBe(false);
    expect(got.firstFailingEdge).toBe("signing_key");
  });

  it("refuses a W3C credential whose expiry axis failed", () => {
    const receipt = receiptOf("w3c-vc-06-expired");
    const keyProvider = keyProviderFor(join(CORPUS, "w3c-vc-06-expired"), "w3c-vc");
    const result = verify(receipt, ADAPTERS, keyProvider);
    expect(result.verdict).toBe("verified");
    expect(result.axes.find((a) => a.axis === "expiry")?.result).toBe("FAIL");
    const got = checkPeerReceipt(receipt, { keyProvider });
    expect(got.accepted).toBe(false);
    expect(got.rule).toBe("expiry");
    expect(got.firstFailingEdge).toBe("expiry");
  });
});
