/**
 * Asqav-native adapter, a port of the Python oracle's `asqav_native.py`. Two
 * wire shapes route here, mutually exclusive at detection: the compliance
 * envelope and the flat hash-mode receipt
 */

import {
  FormatAdapter,
  type AxisCheck,
  type ChainStep,
  type ExtraAxis,
  type KeyProvider,
  type SignatureMaterial,
  type VerificationContext,
} from "../adapter.js";
import {
  JCS_UTF16_CUTOVER,
  asqavJcs,
  asqavJcsPreCutover,
  hasSupplementaryMemberName,
  isCurrentProfileVersion,
  profileRangeNote,
} from "../canonical.js";
import { FAIL, PASS, sha256Hex, verifySignature } from "../crypto.js";
import { isLowerHex } from "./acta.js";
import {
  AMBIGUOUS_KID_NOTE,
  FIRST_RECEIPT_SEED,
  b64decode,
  checkExpiry,
  checkIssuerBinding,
  checkCounterpartyBinding,
  boundCounterpartyKid,
  checkKeyBinding,
  checkKeyStatus,
  checkPayloadDigest,
  firstNonEmpty,
  mayClaimNonce,
  checkSkew,
  checkNonce,
  checkOrgBinding,
  checkOuterCopies,
  checkStructure,
  FLAT_SIGNED_OPTIONAL,
  isRecognisedWireVersion,
  keyIssuerOf,
  keyOrgOf,
  normaliseEnvelope,
  resolveSigningKey,
  revokedAtOf,
} from "../vrShim.js";

/**
 * Field set the cloud's hash-mode signer canonicalises (for the structure
 * check)
 */
const HASH_MODE_FIELDS = [
  "v",
  "mode",
  "hash",
  "hash_algo",
  "metadata",
  "server_timestamp",
  "action_id",
  "agent_id",
  "org_id",
  "policy_digest",
  "policy_decision",
] as const;

function isRecord(v: unknown): v is Record<string, unknown> {
  return v !== null && typeof v === "object" && !Array.isArray(v);
}

/**
 * True for a flat hash-mode signature receipt (mode=hash, null payload, a
 * sig)
 */
// Claims belonging to the signed payload; hash mode signs the flat fields only,
// so a thumbprint or seq pasted onto one binds nothing.
const UNSIGNED_CLAIM_FIELDS = ["issuer_id", "previousReceiptHash", "key_thumbprint", "seq"];

/**
 * alg plus raw public-key bytes of the resolved directory entry. The directory
 * publishes standard base64 while an AKP thumbprint is over unpadded base64url,
 * so the decode precedes the digest
 */
function resolvedKeyMaterial(
  entry: Record<string, unknown> | null,
): readonly [unknown, Uint8Array | null] {
  if (entry === null) return [null, null];
  try {
    return [entry.alg, b64decode(entry.public_key as string)];
  } catch {
    return [entry.alg, null];
  }
}

function isHashMode(doc: Record<string, unknown>): boolean {
  // Routing reads the shape of the signed unit only: a record payload is the
  // compliance signed unit, any other shape routes here (mirrors _is_hash_mode).
  if (doc.mode !== "hash" || isRecord(doc.payload)) return false;
  return Boolean(doc.signature_b64 || doc.signature);
}

/** Normalise to the signed payload regardless of envelope nesting. */
function payloadOf(doc: Record<string, unknown>): Record<string, unknown> {
  const env = normaliseEnvelope(doc);
  const p = env.payload;
  return isRecord(p) ? p : env;
}

// Mirror of Python _counterparty_commitment_reached: the binding reaches its
// envelope hash, so the originating envelope's numbers are digest-covered
function counterpartyCommitmentReached(payload: Record<string, unknown>, origin: unknown): boolean {
  const cpb = payload.counterparty_binding;
  if (!isRecord(cpb) || cpb.scope !== "envelope_minus_anchors") return false;
  if (typeof cpb.receipt_ref !== "string" || cpb.receipt_ref === "") return false;
  const digest = cpb.envelope_hash;
  if (typeof digest !== "string" || !/^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/.test(digest)) {
    return false;
  }
  if (Buffer.from(digest, "base64").length !== 32) return false;
  const ack = cpb.expect_ack_from;
  if (ack !== undefined && ack !== null && typeof ack !== "string") return false;
  return isRecord(origin);
}

/** Flat object the cloud hash-mode path signs, before canonicalisation */
export function flatSignedFields(doc: Record<string, unknown>): Record<string, unknown> {
  const fields: Record<string, unknown> = {
    // Displayed v binds the signature: a relabelled copy rebuilds other
    // bytes and fails crypto instead of inheriting the old PASS
    v: doc.v ?? null,
    mode: "hash",
    hash: doc.hash ?? null,
    // Signer defaults stand in for an omitted member only; one that is present
    // goes in as it stands, whatever its type
    hash_algo: doc.hash_algo === undefined ? "sha256" : doc.hash_algo,
    metadata: doc.metadata === undefined ? {} : doc.metadata,
    server_timestamp: doc.server_timestamp ?? null,
    action_id: doc.action_id ?? null,
    agent_id: doc.agent_id ?? null,
    org_id: doc.org_id ?? null,
    policy_digest: doc.policy_digest ?? null,
    policy_decision: doc.policy_decision ?? null,
  };
  // Link presence picks the set: absent is the 11-field body, null signs
  if (hasOwn(doc, "previous_receipt_hash")) {
    fields.previous_receipt_hash = doc.previous_receipt_hash ?? null;
  }
  return { ...fields, ...flatOutcomeFields(doc) };
}

/** Each outcome field is signed when set and not null */
function flatOutcomeFields(doc: Record<string, unknown>): Record<string, unknown> {
  const set = FLAT_SIGNED_OPTIONAL.filter((name) => hasOwn(doc, name) && doc[name] != null);
  return Object.fromEntries(set.map((name) => [name, doc[name]]));
}

/** Own-member read; inherited prototype members never select or validate. */
function hasOwn(obj: Record<string, unknown>, key: string): boolean {
  return Object.prototype.hasOwnProperty.call(obj, key);
}

/**
 * Decode signature material; empty on malformed input so verify FAILs, never
 * crashes
 */
function safeB64(value: unknown): Uint8Array {
  if (typeof value !== "string") return new Uint8Array(0);
  try {
    return b64decode(value);
  } catch {
    return new Uint8Array(0);
  }
}

/** Coerce the context hint to epoch ms; unparseable means wall clock. */
function resolveEvaluationNowMs(evaluationTime: unknown): number {
  if (typeof evaluationTime === "number" && Number.isFinite(evaluationTime)) return evaluationTime;
  if (typeof evaluationTime === "string") {
    const ms = Date.parse(evaluationTime);
    if (!Number.isNaN(ms)) return ms;
  }
  return Date.now();
}

export class AsqavNativeAdapter extends FormatAdapter {
  readonly name = "asqav-native";

  /**
   * Shared per instance, so a duplicate (issuer_id, nonce) pair is flagged
   * (draft 5.7)
   */
  private readonly seenNonces = new Set<string>();

  detect(doc: Record<string, unknown>): boolean {
    if (isHashMode(doc)) return true;
    const sig = doc.signature;
    // An ACTA receipt carries a lowercase-hex sig; decline it so the formats
    // stay disjoint
    if (isRecord(sig) && isLowerHex(sig.sig)) return false;
    const payload = doc.payload;
    if (isRecord(payload) && "previousReceiptHash" in payload) return true;
    // A bare payload (the conformance-vector shape) is also Asqav-native.
    return "previousReceiptHash" in doc && "issuer_id" in doc;
  }

  extractSignature(doc: Record<string, unknown>): SignatureMaterial {
    if (isHashMode(doc)) {
      return {
        sig: safeB64(doc.signature_b64 || doc.signature || ""),
        alg: doc.algorithm === undefined ? "ML-DSA-65" : (doc.algorithm as string),
        kid: (doc.key_id as string) ?? "",
      };
    }
    const env = normaliseEnvelope(doc);
    let sigObj = env.signature;
    if (typeof sigObj === "string") {
      sigObj = { alg: "ML-DSA-65", kid: payloadOf(doc).issuer_id ?? "", sig: sigObj };
    }
    const so = isRecord(sigObj) ? sigObj : {};
    return {
      sig: safeB64(so.sig ?? ""),
      alg: so.alg === undefined ? "ML-DSA-65" : (so.alg as string),
      kid: (so.kid as string) ?? "",
    };
  }

  // The key resolution every axis reads; kid sits outside the signed bytes,
  // so a second independent lookup would be attacker-steerable
  private signingKeyResolution(
    doc: Record<string, unknown>,
    jwks: Record<string, unknown>,
  ): readonly [Record<string, unknown> | null, boolean] {
    const payload = payloadOf(doc);
    return resolveSigningKey(jwks, {
      kid: this.extractSignature(doc).kid,
      agentId: firstNonEmpty(payload.agent_id, doc.agent_id),
      issuerId: payload.issuer_id,
      orgId: firstNonEmpty(payload.org_id, doc.org_id),
      keyThumbprint: payload.key_thumbprint,
    });
  }

  /** The one JWKS entry this receipt's signature is checked against. */
  private signingKeyEntry(
    doc: Record<string, unknown>,
    jwks: Record<string, unknown>,
  ): Record<string, unknown> | null {
    return this.signingKeyResolution(doc, jwks)[0];
  }

  /** outer_copies, weighed against the verifying key and its kid. */
  private outerCopies(
    doc: Record<string, unknown>, msg: Uint8Array, verifying: Uint8Array | null,
    entry: Record<string, unknown> | null, jwks: Record<string, unknown>,
  ): readonly ["PASS" | "FAIL", string] {
    const signer = verifying === null ? null : entry;
    const kid = typeof signer?.kid === "string" ? signer.kid : null;
    return checkOuterCopies(doc, msg, verifying, kid, signer, jwks);
  }

  /** The resolved key when the signature verifies under it, else null. */
  private verifyingKey(
    doc: Record<string, unknown>, pk: Uint8Array | null, msg: Uint8Array,
  ): Uint8Array | null {
    if (pk === null) return null;
    const sm = this.extractSignature(doc);
    return verifySignature(sm.alg, pk, msg, sm.sig).result === PASS ? pk : null;
  }

  resolveKey(
    doc: Record<string, unknown>,
    keyProvider: KeyProvider,
  ): readonly [Uint8Array | null, string] {
    const jwks = (keyProvider ?? { keys: [] }) as Record<string, unknown>;
    const kid = this.extractSignature(doc).kid;
    const [entry, ambiguous] = this.signingKeyResolution(doc, jwks);
    if (entry === null) {
      return [null, ambiguous ? AMBIGUOUS_KID_NOTE : `kid '${kid}' not in jwks directory`];
    }
    const pk = b64decode(entry.public_key as string);
    const status = (entry.status as string) ?? null;
    if (kid && kid === entry.kid) {
      return [pk, `resolved kid ${kid} (status=${status})`];
    }
    return [pk, `resolved agent key ${entry.kid} (status=${status})`];
  }

  // The ranges profilePrecheck checks: the signature object only when anchored
  signedParts(doc: Record<string, unknown>, chained = false): unknown[] {
    if (chained) return [payloadOf(doc)];
    if (isHashMode(doc)) return [flatSignedFields(doc)];
    const env = normaliseEnvelope(doc);
    const anchored = Array.isArray(env.anchors) && env.anchors.length > 0 && isRecord(env.signature);
    return anchored ? [payloadOf(doc), env.signature] : [payloadOf(doc)];
  }

  // When a counterparty binding commits to an originating envelope's hash, its
  // payload and signature enter the digest even outside v1 profile prechecks.
  committedContextParts(doc: Record<string, unknown>, context: VerificationContext): unknown[] {
    if (isHashMode(doc)) return [];
    const origin = context.originatingEnvelope;
    if (!counterpartyCommitmentReached(payloadOf(doc), origin) || !isRecord(origin)) return [];
    const parts: unknown[] = [];
    if ("payload" in origin) parts.push(origin.payload);
    if ("signature" in origin) parts.push(origin.signature);
    return parts;
  }

  signingInput(doc: Record<string, unknown>): Uint8Array {
    if (isHashMode(doc)) {
      return this.hashModeSigningInput(doc);
    }
    // Asqav signs the canonical bytes of the payload directly, no pre-hash.
    return asqavJcs(payloadOf(doc));
  }

  // Only a payload-mode receipt issued before the cutover with a member name
  // above U+FFFF has a dated dialect; hash-mode members are ASCII, so both
  // orders coincide there
  preCutoverSigningInput(doc: Record<string, unknown>): Uint8Array | null {
    if (isHashMode(doc)) return null;
    const payload = payloadOf(doc);
    if (!hasSupplementaryMemberName(payload)) return null;
    const issued = Date.parse(String(payload.issued_at ?? ""));
    if (Number.isNaN(issued) || issued >= Date.parse(JCS_UTF16_CUTOVER)) return null;
    return asqavJcsPreCutover(payload);
  }

  private hashModeSigningInput(doc: Record<string, unknown>): Uint8Array {
    return asqavJcs(flatSignedFields(doc));
  }

  chainStep(doc: Record<string, unknown>): ChainStep {
    if (isHashMode(doc)) {
      // A hash-mode signature receipt carries no in-band chain link of its own.
      return { prevField: null, isGenesis: true, recompute: () => "" };
    }
    const prev = payloadOf(doc).previousReceiptHash;
    const isGenesis = prev === FIRST_RECEIPT_SEED;
    return {
      prevField: (prev as string | null) ?? null,
      isGenesis,
      recompute: (pred) => sha256Hex(asqavJcs(payloadOf(pred))),
    };
  }

  schema(doc: Record<string, unknown>): AxisCheck {
    if (isHashMode(doc)) {
      const missing = HASH_MODE_FIELDS.filter(
        (f) => (doc[f] === undefined || doc[f] === null) && f !== "policy_digest",
      );
      if (missing.length > 0) {
        return ["FAIL", `hash-mode receipt missing fields: ${missing.join(",")}`];
      }
      const wrong = [
        ...(typeof doc.hash_algo === "string" ? [] : ["hash_algo"]),
        ...(isRecord(doc.metadata) ? [] : ["metadata"]),
      ];
      if (wrong.length > 0) {
        return ["FAIL", `hash-mode receipt members of a wrong type: ${wrong.join(",")}`];
      }
      // A claim outside the signed field set is unauthenticated whatever it
      // says
      const unsigned = UNSIGNED_CLAIM_FIELDS.filter((f) => f in doc);
      if (unsigned.length > 0) {
        return [
          "FAIL",
          `hash-mode receipt carries claim fields its signature does not cover: ${unsigned.join(",")}`,
        ];
      }
      // Absence FAILs above; here the value must be a recognised integer
      const hv = doc.v;
      if (!isRecognisedWireVersion(hv)) {
        return ["SKIPPED", `unsupported wire version ${JSON.stringify(hv)}: unverifiable under this document, reported not failed`];
      }
      return ["PASS", "hash-mode signature receipt; required flat fields present"];
    }
    return checkStructure(payloadOf(doc));
  }

  // Gate on expiry, signing key revocation status, and its issuer (mirrors
  // Python extra_axes). The key axes are a no-op when the key is absent; the
  // signature axis handles that
  extraAxesWithContext(
    doc: Record<string, unknown>, keyProvider: KeyProvider, context: VerificationContext,
  ): ExtraAxis[] {
    const axes = this.extraAxes(doc, keyProvider, context);
    if (context.originatingEnvelope == null) return axes;
    const signed = isHashMode(doc) ? {} : payloadOf(doc);
    const signature = isRecord(doc.signature) ? doc.signature : isRecord(doc.signature_envelope) ? doc.signature_envelope : {};
    const baseline = checkCounterpartyBinding(signed, undefined, signature.kid ?? null);
    const entry = this.signingKeyEntry(doc, (keyProvider ?? { keys: [] }) as Record<string, unknown>);
    const kid = entry === null ? signature.kid ?? null : boundCounterpartyKid(signature.kid, entry.kid, keyIssuerOf(entry));
    const outcome = checkCounterpartyBinding(signed, context.originatingEnvelope, kid);
    return axes.map(axis => axis[0] === "counterparty" && axis[1] === baseline[0] && axis[2] === baseline[1]
      ? ["counterparty", ...outcome] : axis);
  }

  extraAxes(doc: Record<string, unknown>, keyProvider: KeyProvider, context: VerificationContext = {}): ExtraAxis[] {
    const hashMode = isHashMode(doc);
    const nowMs = resolveEvaluationNowMs(context.evaluationTime);
    const axes: ExtraAxis[] = [];
    const jwks = (keyProvider ?? { keys: [] }) as Record<string, unknown>;
    const entry = this.signingKeyEntry(doc, jwks);
    // Reported before the no-entry return, so a receipt binding no thumbprint
    // still says so rather than dropping the axis when nothing resolved.
    const [boundAlg, boundPk] = resolvedKeyMaterial(entry);
    const signedUnit = hashMode ? {} : payloadOf(doc);
    axes.push(["key_binding", ...checkKeyBinding(signedUnit, boundAlg, boundPk)]);
    // No database offline, so a claimed binding reports unresolved rather than
    // riding along as corroboration nobody checked
    const signature = isRecord(doc.signature) ? doc.signature : isRecord(doc.signature_envelope) ? doc.signature_envelope : {};
    axes.push(["counterparty", ...checkCounterpartyBinding(signedUnit, undefined, signature.kid ?? null)]);
    const [pdRes, pdNote] = checkPayloadDigest(signedUnit);
    // ExtraAxis stays a 3-tuple; applicability rides the direct return
    axes.push(["payload_digest", pdRes, pdNote]);
    // Hash mode signs no issued_at, so skew reads the flat server_timestamp
    // there
    const stamp = hashMode ? doc.server_timestamp : signedUnit.issued_at;
    axes.push(["skew", ...checkSkew(stamp, nowMs)]);
    // Plain copies beside the signed payload are weighed against it; the key is
    // the one the signature verified under
    const msg = this.signingInput(doc);
    const verifying = this.verifyingKey(doc, boundPk, msg);
    axes.push(["outer_copies", ...this.outerCopies(doc, msg, verifying, entry, jwks)]);
    if (entry !== null) axes.push(...this.keyAxes(doc, entry));
    const claim = mayClaimNonce([["signature", verifying === null ? FAIL : PASS, ""], ...axes]);
    // Expiry reads only the signed bytes, so no key is needed. Hash mode signs
    // no expires_at, and reading the flat doc would gate on an uncovered field
    return [
      ["expiry", ...checkExpiry(signedUnit, nowMs)],
      ["nonce", ...checkNonce(signedUnit, this.seenNonces, { claim })],
      ...axes,
    ];
  }

  /** key_status and issuer_bind of the resolved directory entry. */
  private keyAxes(doc: Record<string, unknown>, entry: Record<string, unknown>): ExtraAxis[] {
    const hashMode = isHashMode(doc);
    // Both wire shapes name their issuer inside the signed bytes: issuer_id in
    // compliance mode, org_id in hash mode.
    const issuedAt = hashMode
      ? String(doc.server_timestamp ?? "")
      : String(payloadOf(doc).issued_at ?? "");
    // Offline anchor presence is unverifiable (anchors unsigned); pass false
    // so a forged anchor never rides a revoked key to PASS.
    const status = (entry.status as string) ?? null;
    const [res, note] = checkKeyStatus(status, issuedAt, revokedAtOf(entry), false,
      typeof entry.revocation_reason === "string" ? entry.revocation_reason : null);
    // The key that verified is bound back to the issuer the signed bytes name.
    const keyIssuer = keyIssuerOf(entry);
    const [bindRes, bindNote] = hashMode
      ? checkOrgBinding(keyIssuer, keyOrgOf(entry), doc.org_id)
      : checkIssuerBinding(keyIssuer, payloadOf(doc).issuer_id);
    return [
      ["key_status", res, note],
      ["issuer_bind", bindRes, bindNote],
    ];
  }

  // Hash mode signs the flat field set only, so a seq sitting there binds
  // nothing
  seqOf(doc: Record<string, unknown>): unknown {
    if (isHashMode(doc)) return null;
    return payloadOf(doc).seq ?? null;
  }

  // Surface the v:2 in-body signer. null for v:1 and hash-mode. Read only from
  // the signed payload, so a signer appended as loose metadata is never
  // surfaced
  attestation(doc: Record<string, unknown>): Record<string, unknown> {
    if (isHashMode(doc)) return {};
    const signer = payloadOf(doc).signer;
    return signer !== undefined && signer !== null ? { signer } : {};
  }

  /**
   * A hash-mode digest sealed with the org salt is keyed:
   * internally consistent but not third-party re-derivable, so a fully-checked
   * receipt reports verified_keyed, never plain verified
   */
  keyedDigest(doc: Record<string, unknown>): boolean {
    return isHashMode(doc) && doc.hash_algo === "hmac-sha256";
  }

  /** Refuse current-profile digest inputs outside the range, else null. */
  profilePrecheck(
    doc: Record<string, unknown>,
    predecessor: Record<string, unknown> | null = null,
    predecessorFmt: string | null = null,
    originatingEnvelope: unknown = null,
  ): string | null {
    if (isHashMode(doc)) {
      const topV = hasOwn(doc, "v") ? doc.v : undefined;
      if (!isCurrentProfileVersion(topV)) return null;
      return profileRangeNote(flatSignedFields(doc));
    }
    // Python _profile_range_refusal inputs, in order, so verifiers refuse alike
    const signed = payloadOf(doc);
    const v = hasOwn(signed, "v") ? signed.v : undefined;
    if (!isCurrentProfileVersion(v)) return null;
    let note = profileRangeNote(signed);
    if (note !== null) return note;
    const env = normaliseEnvelope(doc);
    if (Array.isArray(env.anchors) && env.anchors.length > 0 && isRecord(env.signature)) {
      note = profileRangeNote(env.signature);
      if (note !== null) return note;
    }
    if (
      predecessor !== null &&
      predecessorFmt === this.name &&
      signed.previousReceiptHash !== FIRST_RECEIPT_SEED
    ) {
      note = profileRangeNote(payloadOf(predecessor));
      if (note !== null) return note;
    }
    if (counterpartyCommitmentReached(signed, originatingEnvelope)) {
      return profileRangeNote(originatingEnvelope);
    }
    return null;
  }
}
