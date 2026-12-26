import { generateKeyPairSync, sign } from "node:crypto";
import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { describe, expect, it } from "vitest";
import SDK_CONSTANTS from "../../python/src/asqav/sdk_constants.json";
import { verifyReceiptOffline } from "../src/index.js";
import { AsqavNativeAdapter } from "../src/verifier/adapters/asqavNative.js";
import { asqavJcs } from "../src/verifier/canonical.js";
import { checkOuterCopies, thumbprintForKey } from "../src/verifier/vrShim.js";

const VECTORS = resolve(__dirname, "../../verifier/conformance-vectors");
const load = (...parts: string[]) => JSON.parse(readFileSync(join(VECTORS, ...parts), "utf-8"));
const LISTED = "not signed, do not rely on: ";

function signed(extra: Record<string, unknown> = {}, thumbprinted = false) {
  const { publicKey, privateKey } = generateKeyPairSync("ed25519");
  const doc = load("asqav-01-genesis-permit", "receipt.json");
  const [first] = load("asqav-01-genesis-permit", "jwks.json").keys;
  Object.assign(doc.payload, { agent_id: "agt_names" }, extra);
  const bytes = publicKey.export({ format: "der", type: "spki" }).subarray(-32);
  const raw = bytes.toString("base64");
  const bound = thumbprinted ? { key_thumbprint: thumbprintForKey("Ed25519", bytes) } : {};
  Object.assign(doc.payload, bound);
  const entry = { ...first, kid: "key_one", alg: "Ed25519", public_key: raw, agent_id: "agt_names", issuer_id: doc.payload.issuer_id };
  const sig = sign(null, Buffer.from(asqavJcs(doc.payload)), privateKey).toString("base64");
  doc.signature = { alg: "Ed25519", kid: "key_one", sig };
  const other = generateKeyPairSync("ed25519").publicKey.export({ format: "der", type: "spki" }).subarray(-32).toString("base64");
  const sibling = { ...entry, kid: "key_two", public_key: other, agent_id: "agt_other" };
  return { doc, jwks: { keys: [{ ...entry, ...bound }, sibling] } };
}

function outer(doc: Record<string, unknown>, keys: Record<string, unknown> | null) {
  const result = verifyReceiptOffline(doc, keys as never);
  return { verdict: result.verdict, axis: result.axes.find((a) => a.axis === "outer_copies") };
}

describe("a name no signature covers", () => {
  it.each([["kid", 5], ["alg", "nonsense"], ["alg", "ML-DSA-65"], ["alg", 5], ["alg", null]])("refuses %s = %j", (member, value) => {
    const { doc, jwks } = signed();
    expect(outer(doc, jwks).verdict).toBe("verified");
    doc.signature[member] = value;
    expect(outer(doc, jwks).verdict).toBe("unverified");
  });

  it.each([
    ["Ed25519", "EdDSA", "verified"], ["EdDSA", "Ed25519", "verified"], ["Ed25519", "ML-DSA-65", "unverified"],
  ])("alg %s under a key published as %s is %s", (claimed, published, verdict) => {
    const { doc, jwks } = signed();
    doc.signature.alg = claimed;
    jwks.keys[0].alg = published;
    expect(outer(doc, jwks).verdict).toBe(verdict);
  });

  it("refuses a kid that names another published key", () => {
    const { doc, jwks } = signed({}, true);
    const axes = () => {
      const all = verifyReceiptOffline(doc, jwks as never).axes;
      return ["signature", "outer_copies"].map((name) => all.find((a) => a.axis === name)?.result);
    };
    expect(axes()).toEqual(["PASS", "PASS"]);
    doc.signature.kid = "key_two";
    expect(axes()).toEqual(["PASS", "FAIL"]);
    expect(outer(doc, jwks).verdict).toBe("unverified");
    // NEGCTL: a second kid of the verifying key is accepted
    jwks.keys[1].public_key = jwks.keys[0].public_key;
    expect(outer(doc, jwks).axis?.result).toBe("PASS");
  });

  it("compares a null algorithm with the published one", () => {
    const { doc, jwks } = signed();
    const [entry] = jwks.keys;
    const key = Buffer.from(entry.public_key, "base64");
    doc.signature.alg = null;
    const [result, note] = checkOuterCopies(doc, Buffer.from(asqavJcs(doc.payload)), key, "key_one", entry, jwks);
    expect([result, note.includes("signature.alg")]).toEqual(["FAIL", true]);
  });

  it("compares a null algorithm beside a flat signature too", () => {
    const { doc, jwks } = signed();
    const [entry] = jwks.keys;
    const key = Buffer.from(entry.public_key, "base64");
    Object.assign(doc, { signature: doc.signature.sig, algorithm: null });
    const copies = () => checkOuterCopies(doc, Buffer.from(asqavJcs(doc.payload)), key, "key_one", entry, jwks);
    expect([copies()[0], copies()[1].includes("signature.alg")]).toEqual(["FAIL", true]);
    expect(outer(doc, jwks).verdict).toBe("unverified");
    // NEGCTL: the published algorithm name is accepted there
    doc.algorithm = "Ed25519";
    expect([copies()[0], outer(doc, jwks).verdict]).toEqual(["PASS", "verified"]);
  });

  it("lists unsigned members in code point order, as Python does", () => {
    const doc = { ...load("acta-01-genesis", "receipt.json"), "\u{1f600}": 1, "\ue000": 1 };
    expect(outer(doc, null).axis?.note).toBe(`${LISTED}\ue000, \u{1f600}`);
  });

  it.each(["key_unknown", "", null])("lists the kid %j that names no published key", (value) => {
    const { doc, jwks } = signed();
    doc.signature.kid = value;
    const reason = SDK_CONSTANTS.KID_NOT_COVERED_NOTE;
    expect(outer(doc, jwks).axis?.note).toBe(`${LISTED}signature.kid; ${reason}`);
    jwks.keys[0].status = "revoked";
    expect(outer(doc, jwks).verdict).toBe("unverified");
  });

  it.each([
    ["acta-01-genesis", ["extra"]],
    ["acta-01-genesis", ["signature", "extra"]],
    ["aerf-01-genesis", ["timestamp"]],
    ["aerf-01-genesis", ["parent_key_id"]],
    ["agentreceipts-up-04-truncated-proof-value", ["proof", "extra"]],
    ["pipelock-ev2-01-proxy-decision", ["signature", "extra"]],
  ])("%s lists %j", (name, path) => {
    const doc = load(name, "receipt.json");
    (path.length === 1 ? doc : doc[path[0]])[path[path.length - 1]] = "x";
    const note = outer(doc, null).axis?.note ?? "";
    expect(note.replace(LISTED, "").split(", ")).toContain(path.join("."));
  });
});

describe("a flat receipt member of another type", () => {
  const flat = {
    v: 1, mode: "hash", hash: "00".repeat(32), hash_algo: "sha256", metadata: {}, server_timestamp: "2026-06-19T00:00:00Z",
    action_id: "a", agent_id: "b", org_id: "c", policy_digest: null, policy_decision: "allow", signature_b64: "AA==",
  };
  const adapter = new AsqavNativeAdapter();
  const bytes = (doc: Record<string, unknown>) => Buffer.from(adapter.signingInput(doc)).toString();

  it.each([["hash_algo", null], ["hash_algo", 0], ["metadata", null], ["metadata", []], ["metadata", ""]])("%s = %j", (member, value) => {
    const changed = { ...flat, [member]: value };
    expect(bytes(changed)).not.toBe(bytes(flat));
    expect(adapter.schema(changed)[0]).toBe("FAIL");
    const omitted = Object.fromEntries(Object.entries(flat).filter(([k]) => k !== member));
    expect(bytes(omitted)).toBe(bytes(flat));
  });
});
