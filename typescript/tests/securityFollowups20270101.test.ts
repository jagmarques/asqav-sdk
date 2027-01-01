// Follow-up gates for the deep Strix findings on the TS surface

import { createHash } from "node:crypto";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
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
  ADAPTERS,
} from "../src/verifier/index.js";
import { MAX_CANONICAL_INTEGER, jcsRfc8785 } from "../src/verifier/canonical.js";
import { verify } from "../src/verifier/core.js";
import { keyProviderFor, loadJson } from "../src/verifier/runner.js";
import {
  MAX_NONCE_INDEX_ENTRIES,
  MAX_NONCE_LENGTH,
  checkNonce,
  parseIsoMs,
} from "../src/verifier/vrShim.js";

const CORPUS = resolve(__dirname, "..", "..", "verifier", "conformance-vectors");
const UNSAFE_INT = MAX_CANONICAL_INTEGER + 2;

function loadVector(name: string, fmt: string, extraFile?: string) {
  const dir = join(CORPUS, name);
  const receipt = loadJson(join(dir, "receipt.json"));
  if (receipt === null) throw new Error(`missing receipt.json for ${name}`);
  const keyProvider = keyProviderFor(dir, fmt);
  const extra = extraFile ? loadJson(join(dir, extraFile)) : null;
  if (extraFile && extra === null) throw new Error(`missing ${extraFile} for ${name}`);
  return { receipt, keyProvider, extra };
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

describe("loadVector propagates malformed key material", () => {
  it("throws SyntaxError instead of swallowing corrupt key json", () => {
    const dir = mkdtempSync(join(tmpdir(), "asqav-bad-key-"));
    try {
      writeFileSync(join(dir, "jwks.json"), "{not json", "utf-8");
      expect(() => keyProviderFor(dir, "asqav-native")).toThrow(SyntaxError);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe("unsafe integers are refused before any axis runs", () => {
  it("refuses a parsed receipt holding an integer past MAX_CANONICAL_INTEGER", () => {
    const { receipt, keyProvider } = loadVector("aerf-01-genesis", "aerf");
    receipt.extra = UNSAFE_INT;
    const result = verify(receipt, ADAPTERS, keyProvider);
    expect(result.verdict).toBe("unverified");
    expect(result.axes[0]?.note).toContain("excluded from the canonical integer range");
  });

  it("accepts MAX_CANONICAL_INTEGER itself and reaches the signature axis", () => {
    const { receipt, keyProvider } = loadVector("aerf-01-genesis", "aerf");
    receipt.extra = MAX_CANONICAL_INTEGER;
    const result = verify(receipt, ADAPTERS, keyProvider);
    expect(result.axes.some((a) => a.axis === "signature")).toBe(true);
    expect(result.axes.some((a) => a.note.includes("canonical integer range"))).toBe(false);
  });

  it("refuses an unsafe integer supplied through keyProvider before signature processing", () => {
    const { receipt, keyProvider } = loadVector("aerf-01-genesis", "aerf");
    expect(verify(receipt, ADAPTERS, keyProvider).verdict).toBe("verified");
    const tainted = { ...(keyProvider as Record<string, unknown>), extra: UNSAFE_INT };
    const result = verify(receipt, ADAPTERS, tainted);
    expect(result.verdict).toBe("unverified");
    expect(result.axes).toHaveLength(1);
    expect(result.axes[0]?.axis).toBe("structure");
    expect(result.axes[0]?.note).toContain("excluded from the canonical integer range");
  });
});

describe("unsigned adapter fields do not trigger unsafe-integer refusal", () => {
  it("ACTA allows unsafe integers in outer metadata and signature.extra, refuses payload", () => {
    const { receipt, keyProvider } = loadVector("acta-01-genesis", "acta");
    expect(verify(receipt, ADAPTERS, keyProvider).verdict).toBe("verified");

    const outer = structuredClone(receipt);
    outer.extra = UNSAFE_INT;
    expect(verify(outer, ADAPTERS, keyProvider).verdict).toBe("verified");

    const sigExtra = structuredClone(receipt);
    (sigExtra.signature as Record<string, unknown>).extra = UNSAFE_INT;
    expect(verify(sigExtra, ADAPTERS, keyProvider).verdict).toBe("verified");

    const signed = structuredClone(receipt);
    (signed.payload as Record<string, unknown>).extra = UNSAFE_INT;
    const res = verify(signed, ADAPTERS, keyProvider);
    expect(res.verdict).toBe("unverified");
    expect(res.axes[0]?.note).toContain("canonical integer range");
  });

  it("AERF allows unsafe integer in unsigned timestamp, refuses signed field", () => {
    const { receipt, keyProvider } = loadVector("aerf-01-genesis", "aerf");
    const unsigned = { ...receipt, timestamp: UNSAFE_INT };
    expect(verify(unsigned, ADAPTERS, keyProvider).verdict).toBe("verified");

    const signed = { ...receipt, extra: UNSAFE_INT };
    const res = verify(signed, ADAPTERS, keyProvider);
    expect(res.verdict).toBe("unverified");
    expect(res.axes[0]?.note).toContain("canonical integer range");
  });

  it("AgentReceipts allows unsafe integer in proof.extra, refuses signed field", () => {
    const { receipt, keyProvider } = loadVector("agentreceipts-01-didkey-genesis", "agentreceipts");
    const unsigned = structuredClone(receipt);
    (unsigned.proof as Record<string, unknown>).extra = UNSAFE_INT;
    expect(verify(unsigned, ADAPTERS, keyProvider).verdict).toBe("verified");

    const signed = structuredClone(receipt);
    signed.extra = UNSAFE_INT;
    const res = verify(signed, ADAPTERS, keyProvider);
    expect(res.verdict).toBe("unverified");
    expect(res.axes[0]?.note).toContain("canonical integer range");
  });

  it("W3C VC ignores unsafe integer in unsigned doc @context suffix, refuses signed prefix", () => {
    const { receipt, keyProvider } = loadVector("w3c-vc-01-didweb-happy-path", "w3c-vc");
    const ctx = receipt["@context"] as unknown[];
    const proof = receipt.proof as Record<string, unknown>;

    const unsigned = structuredClone(receipt);
    (unsigned.proof as Record<string, unknown>)["@context"] = [...ctx];
    (unsigned["@context"] as unknown[]).push(UNSAFE_INT);
    expect(verify(unsigned, ADAPTERS, keyProvider).axes.some((a) => a.note.includes("canonical integer range"))).toBe(false);

    const signed = structuredClone(receipt);
    (signed.proof as Record<string, unknown>)["@context"] = [...ctx, UNSAFE_INT];
    (signed["@context"] as unknown[]).push(UNSAFE_INT);
    const res = verify(signed, ADAPTERS, keyProvider);
    expect(res.verdict).toBe("unverified");
    expect(res.axes[0]?.note).toContain("canonical integer range");
    expect(proof["@context"]).toBeUndefined();
  });

  it("v2 ack checks committed originatingEnvelope payload and signature, not unsigned metadata", () => {
    const { receipt, keyProvider, extra: origin } = loadVector(
      "asqav-31-counterparty-scope-match",
      "asqav-native",
      "originating_envelope.json",
    );
    const v2 = structuredClone(receipt);
    (v2.payload as Record<string, unknown>).v = 2;

    const okOrigin = { ...(origin as Record<string, unknown>), unsigned_meta: UNSAFE_INT };
    const okRes = verify(v2, ADAPTERS, keyProvider, null, { originatingEnvelope: okOrigin });
    expect(okRes.axes.some((a) => a.note.includes("canonical integer range"))).toBe(false);

    const badPayload = structuredClone(origin as Record<string, unknown>);
    (badPayload.payload as Record<string, unknown>).extra = UNSAFE_INT;
    const res1 = verify(v2, ADAPTERS, keyProvider, null, { originatingEnvelope: badPayload });
    expect(res1.verdict).toBe("unverified");
    expect(res1.axes[0]?.note).toContain("canonical integer range");

    const badSig = structuredClone(origin as Record<string, unknown>);
    (badSig.signature as Record<string, unknown>).extra = UNSAFE_INT;
    const res2 = verify(v2, ADAPTERS, keyProvider, null, { originatingEnvelope: badSig });
    expect(res2.verdict).toBe("unverified");
    expect(res2.axes[0]?.note).toContain("canonical integer range");
  });
});

describe("checkNonce bounds, type checks, and atomic whole-record eviction", () => {
  it("enforces string types and both sides of MAX_NONCE_LENGTH", () => {
    const seen = new Set<string>();
    expect(checkNonce({ nonce: "n".repeat(MAX_NONCE_LENGTH), issuer_id: "i".repeat(MAX_NONCE_LENGTH) }, seen)[0]).toBe("PASS");
    const before = new Set(seen);
    for (const bad of [
      { nonce: "n".repeat(MAX_NONCE_LENGTH + 1), issuer_id: "iss" },
      { nonce: "ok", issuer_id: "i".repeat(MAX_NONCE_LENGTH + 1) },
      { nonce: 123, issuer_id: "iss" },
      { nonce: "ok", issuer_id: null },
    ]) {
      expect(checkNonce(bad, seen)[0]).toBe("FAIL");
      expect([...seen]).toEqual([...before]);
    }
  });

  it("evicts complete nonce records together when crossing capacity", () => {
    const seen = new Set<string>();
    const total = MAX_NONCE_INDEX_ENTRIES + 50;
    for (let i = 0; i < total; i++) {
      expect(checkNonce({ nonce: `n${i}`, issuer_id: "iss" }, seen)[0]).toBe("PASS");
    }
    expect(seen.size).toBeGreaterThan(0);
    expect(seen.size).toBeLessThanOrEqual(MAX_NONCE_INDEX_ENTRIES);
    expect(seen.size % 2).toBe(0);

    const pairMarker = (issuer: string, nonce: string) =>
      `p:${createHash("sha256").update(JSON.stringify([issuer, nonce])).digest("hex")}`;
    const retained: number[] = [];
    for (let i = 0; i < total; i++) {
      if (seen.has(pairMarker("iss", `n${i}`))) retained.push(i);
    }
    expect(retained.length).toBe(seen.size / 2);
    for (const i of retained) {
      expect(checkNonce({ nonce: `n${i}`, issuer_id: "iss" }, seen)[0]).toBe("PASS");
      expect(checkNonce({ nonce: `n${i}`, issuer_id: "iss", action_ref: "other" }, seen)[0]).toBe("FAIL");
    }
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
      expect(Buffer.compare(signed, plain)).not.toBe(0);
      if (rawText) expect(signed.toString("utf-8")).toContain('"__proto__"');
    });
  }

  it("w3cVc keeps an own __proto__ member inside proof options only", () => {
    const adapter = new W3cVcAdapter();
    const docA = { "@context": ["https://www.w3.org/ns/credentials/v2"], type: ["VerifiableCredential"], proof: { type: "DataIntegrityProof", proofValue: "z1" } };
    const docB = { "@context": ["https://www.w3.org/ns/credentials/v2"], type: ["VerifiableCredential"], proof: withOwnProto({ type: "DataIntegrityProof", proofValue: "z1" }) };
    const sigA = Buffer.from(adapter.signingInput(docA));
    const sigB = Buffer.from(adapter.signingInput(docB));
    // First 32 bytes are proof-options hash; last 32 bytes are unsecured-document hash.
    expect(Buffer.compare(sigA.subarray(0, 32), sigB.subarray(0, 32))).not.toBe(0);
    expect(Buffer.compare(sigA.subarray(32), sigB.subarray(32))).toBe(0);
    // Sanity check unsecured doc digest is unchanged.
    expect(jcsRfc8785({ "@context": docA["@context"], type: docA.type })).toEqual(
      jcsRfc8785({ "@context": docB["@context"], type: docB.type }),
    );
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

describe("acceptor refuses in-band signing keys and honors evaluation clock", () => {
  it("refuses a did:key receipt the verifier accepts", () => {
    const { receipt } = loadVector("w3c-vc-08-didkey-happy-path", "w3c-vc");
    const result = verify(receipt, ADAPTERS);
    expect(result.verdict).toBe("verified");
    const got = checkPeerReceipt(receipt);
    expect(got.accepted).toBe(false);
    expect(got.rule).toBe("verifier");
    expect(got.firstFailingEdge).toBe("signing_key");
    expect(got.failureClass).toBe("unverifiable");
  });

  it("refuses an authproof receipt with an inline signerPublicKey", () => {
    const { receipt } = loadVector("authproof-01-genesis-real-sdk", "authproof");
    const result = verify(receipt, ADAPTERS);
    expect(result.verdict).toBe("verified");
    const got = checkPeerReceipt(receipt);
    expect(got.accepted).toBe(false);
    expect(got.firstFailingEdge).toBe("signing_key");
  });

  it("admits a JWKS-verified native receipt carrying unrelated signerPublicKey metadata", () => {
    const { receipt, keyProvider } = loadVector("asqav-01-genesis-permit", "asqav-native");
    const decorated = {
      ...receipt,
      signerPublicKey: { kty: "EC", crv: "P-256", x: "unused", y: "unused" },
      issuer: "did:key:z6MkmUnrelated",
    };
    const got = checkPeerReceipt(decorated, { keyProvider });
    expect(got.accepted).toBe(true);
  });

  it("refuses a W3C credential whose expiry axis failed", () => {
    const { receipt, keyProvider } = loadVector("w3c-vc-06-expired", "w3c-vc");
    const result = verify(receipt, ADAPTERS, keyProvider);
    expect(result.verdict).toBe("verified");
    expect(result.axes.find((a) => a.axis === "expiry")?.result).toBe("FAIL");
    const got = checkPeerReceipt(receipt, { keyProvider });
    expect(got.accepted).toBe(false);
    expect(got.rule).toBe("expiry");
    expect(got.firstFailingEdge).toBe("expiry");
  });

  it("honors options.now for W3C validity windows on both sides", () => {
    const { receipt, keyProvider } = loadVector("w3c-vc-01-didweb-happy-path", "w3c-vc");
    const before = checkPeerReceipt(receipt, {
      keyProvider,
      now: new Date("2026-07-31T23:59:59Z"),
    });
    expect(before.accepted).toBe(false);
    expect(before.rule).toBe("expiry");

    const inside = checkPeerReceipt(receipt, {
      keyProvider,
      now: new Date("2026-09-01T00:00:00Z"),
    });
    expect(inside.accepted).toBe(true);

    const after = checkPeerReceipt(receipt, {
      keyProvider,
      now: new Date("2027-08-01T00:00:01Z"),
    });
    expect(after.accepted).toBe(false);
    expect(after.rule).toBe("expiry");
  });

  it("refuses a numeric challenge without throwing", () => {
    const { receipt, keyProvider } = loadVector("asqav-01-genesis-permit", "asqav-native");
    const got = checkPeerReceipt(receipt, {
      keyProvider,
      challenge: 12345 as unknown as string,
    });
    expect(got.accepted).toBe(false);
    expect(got.rule).toBe("challenge");
  });
});
