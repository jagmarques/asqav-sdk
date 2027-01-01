/**
 * ACTA adapter (draft-farley-acta-signed-receipts-02): Ed25519 over the JCS of
 * `payload`, hex sig. Kept disjoint from Asqav-native by sig encoding and the
 * `anchors` key; Commitment Mode is not implemented
 */

import {
  FormatAdapter,
  type AxisCheck,
  type ChainStep,
  type KeyProvider,
  type SignatureMaterial,
} from "../adapter.js";
import { jcs } from "../canonical.js";
import { sha256Hex } from "../crypto.js";
import { b64decode } from "../vrShim.js";

/**
 * True for a non-empty even-length lowercase-hex string (an ACTA signature)
 */
export function isLowerHex(s: unknown): boolean {
  return (
    typeof s === "string" &&
    s.length > 0 &&
    s.length % 2 === 0 &&
    /^[0-9a-f]+$/.test(s)
  );
}

function hexToBytes(hex: string): Uint8Array {
  const out = new Uint8Array(hex.length / 2);
  for (let i = 0; i < out.length; i++) {
    out[i] = parseInt(hex.slice(i * 2, i * 2 + 2), 16);
  }
  return out;
}

function asRecord(v: unknown): Record<string, unknown> {
  return v !== null && typeof v === "object" && !Array.isArray(v) ? (v as Record<string, unknown>) : {};
}

export class ActaAdapter extends FormatAdapter {
  readonly name = "acta";

  detect(doc: Record<string, unknown>): boolean {
    const payload = doc.payload;
    const sig = doc.signature;
    const payloadIsObj = payload !== null && typeof payload === "object" && !Array.isArray(payload);
    const sigIsObj = sig !== null && typeof sig === "object" && !Array.isArray(sig);
    if (!payloadIsObj || !sigIsObj) return false;
    if ("anchors" in doc) return false; // Asqav-native envelope marker; never ACTA.
    return isLowerHex((sig as Record<string, unknown>).sig);
  }

  extractSignature(doc: Record<string, unknown>): SignatureMaterial {
    const sig = asRecord(doc.signature);
    return {
      sig: hexToBytes((sig.sig as string) ?? ""),
      alg: (sig.alg as string) ?? "EdDSA",
      kid: (sig.kid as string) ?? "",
    };
  }

  resolveKey(
    doc: Record<string, unknown>,
    keyProvider: KeyProvider,
  ): readonly [Uint8Array | null, string] {
    const kid = (asRecord(doc.signature).kid as string) ?? "";
    const keys = keyProvider?.keys;
    const jwkKeys = Array.isArray(keys) ? keys.map(asRecord) : [];
    for (const jwk of jwkKeys) {
      if (jwk.kid !== kid) continue;
      if (jwk.kty !== "OKP" || jwk.crv !== "Ed25519") {
        return [null, `kid '${kid}' is not an OKP/Ed25519 JWK`];
      }
      const raw = b64decode(typeof jwk.x === "string" ? jwk.x : "");
      if (raw.length !== 32) {
        return [null, `kid '${kid}' Ed25519 key is ${raw.length} bytes, expected 32`];
      }
      return [raw, `resolved kid ${kid} from ACTA JWK Set`];
    }
    return [null, `kid '${kid}' not in ACTA JWK Set`];
  }

  unsignedMembers(doc: Record<string, unknown>): string[] {
    const checked = ["alg", "kid", "sig"];
    const top = Object.keys(doc).filter((k) => k !== "payload" && k !== "signature");
    return [...top, ...Object.keys(asRecord(doc.signature)).filter((k) => !checked.includes(k)).map((k) => `signature.${k}`)];
  }

  signedParts(doc: Record<string, unknown>, chained = false): unknown[] {
    // Signature covers payload only; chain hash covers the full receipt.
    return chained ? [doc] : [asRecord(doc.payload)];
  }

  signingInput(doc: Record<string, unknown>): Uint8Array {
    // Baseline: Ed25519 signs the JCS bytes of the payload directly, no
    // pre-hash
    return jcs(asRecord(doc.payload));
  }

  chainStep(doc: Record<string, unknown>): ChainStep {
    const payload = asRecord(doc.payload);
    const prev = payload.previousReceiptHash;
    const isGenesis = !("previousReceiptHash" in payload);
    // Chain hash covers the full predecessor receipt, signature included.
    // The carried value selects the recomputed form: ACTA -03 §6.7 carries
    // "sha256:" + hex, -02 the bare hex. An unknown prefix never normalises
    // into a pass - the comparison just fails, as a wrong digest does.
    return {
      prevField: (prev as string | null) ?? null,
      isGenesis,
      recompute: (pred) => {
        const hex = sha256Hex(jcs(pred));
        return typeof prev === "string" && prev.startsWith("sha256:") ? `sha256:${hex}` : hex;
      },
    };
  }

  schema(doc: Record<string, unknown>): AxisCheck {
    const payload = doc.payload;
    const sig = doc.signature;
    const payloadIsObj = payload !== null && typeof payload === "object" && !Array.isArray(payload);
    const sigIsObj = sig !== null && typeof sig === "object" && !Array.isArray(sig);
    if (!payloadIsObj || !sigIsObj) {
      return ["FAIL", "ACTA receipt needs object payload and signature"];
    }
    const p = payload as Record<string, unknown>;
    const s = sig as Record<string, unknown>;
    const missing: string[] = [];
    // Require only the temporal anchor + signature triple; `type`/`issuer_id`
    // are OPTIONAL Asqav-profile fields
    for (const f of ["issued_at"]) {
      if (!(f in p)) missing.push(f);
    }
    for (const f of ["alg", "kid", "sig"]) {
      if (!(f in s)) missing.push(`signature.${f}`);
    }
    // Rev-02 Asqav profile: with `type`, `issuer_id` is required too
    if ("type" in p) {
      if (typeof p.type !== "string" || p.type.length === 0) {
        return ["FAIL", "type must be a non-empty namespaced string"];
      }
      if (!("issuer_id" in p)) missing.push("issuer_id");
    }
    if (missing.length > 0) {
      return ["FAIL", `missing required fields: ${missing.join(",")}`];
    }
    if ("previousReceiptHash" in p && p.previousReceiptHash === null) {
      return ["FAIL", "genesis must omit previousReceiptHash, not set it null"];
    }
    // False-attestation guard: when the Asqav-profile `issuer_id` is present it
    // MUST match the signing kid. Absent it, there is nothing to contradict.
    if ("issuer_id" in p && p.issuer_id !== s.kid) {
      return ["FAIL", "issuer_id must match signature.kid"];
    }
    if (s.alg !== "EdDSA" && s.alg !== "Ed25519") {
      return ["FAIL", `unsupported ACTA alg ${JSON.stringify(s.alg)}; only EdDSA baseline is implemented`];
    }
    return ["PASS", "issued_at + signature triple present; issuer_id (when present) matches kid; EdDSA baseline"];
  }
}
