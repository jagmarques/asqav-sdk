import { describe, expect, it } from "vitest";

import { b58btcDecode, resolveEd25519Key } from "../src/verifier/did.js";

const RAW = Uint8Array.from({ length: 32 }, (_v, i) => i);
const X = Buffer.from(RAW).toString("base64").replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
const DID = "did:web:example.com";

function jwkDoc(x: string): Record<string, unknown> {
  const vm = { id: `${DID}#k`, publicKeyJwk: { kty: "OKP", crv: "Ed25519", x } };
  return { verificationMethod: [vm], assertionMethod: [`${DID}#k`] };
}

describe("DID resolver bounds", () => {
  it("caps base58btc input at 256 chars", () => {
    expect(b58btcDecode("2".repeat(256)).length).toBeGreaterThan(0);
    expect(() => b58btcDecode("2".repeat(257))).toThrow();
  });

  it("refuses an oversized did:key", () => {
    expect(resolveEd25519Key("did:key:z" + "2".repeat(5000))[0]).toBeNull();
  });

  it("resolves a canonical JWK", () => {
    expect(resolveEd25519Key(`${DID}#k`, { [DID]: jwkDoc(X) })[0]).toEqual(RAW);
  });

  it.each([X + "=", X.slice(0, 10) + "!" + X.slice(10), X.slice(0, 10) + "+" + X.slice(11), X.slice(0, -1) + "9", " " + X])(
    "refuses non-canonical base64url %s",
    (x) => {
      expect(resolveEd25519Key(`${DID}#k`, { [DID]: jwkDoc(x) })[0]).toBeNull();
    },
  );

  it("bare DID ignores a keyAgreement-only method", () => {
    const vm = { id: `${DID}#agree`, publicKeyJwk: { kty: "OKP", crv: "Ed25519", x: X } };
    const doc = { verificationMethod: [vm], keyAgreement: [`${DID}#agree`] };
    expect(resolveEd25519Key(DID, { [DID]: doc })[0]).toBeNull();
  });

  it("bare DID resolves an assertionMethod key", () => {
    expect(resolveEd25519Key(DID, { [DID]: jwkDoc(X) })[0]).toEqual(RAW);
  });

  it.each(["keyAgreement", "authentication"])("NEGCTL a fragment of %s resolves only under assertionMethod", (purpose) => {
    const id = `${DID}#other`;
    const vm = { id, publicKeyJwk: { kty: "OKP", crv: "Ed25519", x: X } };
    const doc = { verificationMethod: [vm], [purpose]: [id], assertionMethod: [`${DID}#k`] };
    const [key, note] = resolveEd25519Key(id, { [DID]: doc });
    expect(key).toBeNull();
    expect(note).toContain("no verificationMethod");
    expect(resolveEd25519Key(id, { [DID]: { ...doc, assertionMethod: [id] } })[0]).toEqual(RAW);
  });

  it("a fragment resolves a method embedded in assertionMethod", () => {
    const vm = { id: `${DID}#k`, publicKeyJwk: { kty: "OKP", crv: "Ed25519", x: X } };
    expect(resolveEd25519Key(`${DID}#k`, { [DID]: { assertionMethod: [vm] } })[0]).toEqual(RAW);
  });

  it.each([DID, `${DID}#k`])("skips a method whose id is no text for %s", (didUrl) => {
    const doc = jwkDoc(X);
    (doc.verificationMethod as unknown[]).unshift({ id: [`${DID}#k`] });
    expect(resolveEd25519Key(didUrl, { [DID]: doc })[0]).toEqual(RAW);
  });
});
