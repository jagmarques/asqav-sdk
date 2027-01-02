/**
 * A focused port of the `verify_receipt.py` helpers the Asqav-native and ACTA
 * adapters reuse, so the TS oracle reproduces the same bytes and the same
 * structure verdict as the Python surface
 */

import SDK_CONSTANTS from "../../../python/src/asqav/sdk_constants.json";
import { asqavJcs, exceedsDepth, isRawFloatLeaf } from "./canonical.js";
import { sha256Hex, type VerifyState } from "./crypto.js";
import { profileFault, type ProfileFault } from "../counterparty.js";

/** Mirrors `core/integrity.py` FIRST_RECEIPT_SEED (64 zeros). */
export const FIRST_RECEIPT_SEED = "0".repeat(64);

/** Wall-clock bound on `issued_at`, mirrors Python `SKEW_BOUND_SECONDS`. */
export const SKEW_BOUND_SECONDS = 300;

const REQUIRED_FIELDS = [
  "type",
  "issued_at",
  "issuer_id",
  "action_ref",
  "payload_digest",
  "policy_digest",
  "previousReceiptHash",
  "decision",
] as const;

const ALLOWED_TYPES = new Set([
  "protectmcp:decision",
  "protectmcp:restraint",
  "protectmcp:lifecycle",
  "protectmcp:lifecycle:configuration_change",
  "protectmcp:lifecycle:risk_acceptance",
  "protectmcp:lifecycle:code_authorship",
  "protectmcp:acknowledgment",
  "protectmcp:observation",
  "protectmcp:observation:result_bound",
]);

// Edition this verifier resolves type names against
export const REGISTRY_EDITION = "2026-09-15.v1";

// Upstream registry version the vendored set reconciles:
// v1.1.0 nine plus draft-defined oversight_ruling, pending registration
export const REGISTRY_VERSION = "1.1.0";

// Draft-registered namespaces (anchor iana-type-namespaces), all ten
export const REGISTRY_NAMESPACES: ReadonlySet<string> = new Set([
  "protectmcp:decision",
  "protectmcp:restraint",
  "protectmcp:lifecycle",
  "protectmcp:lifecycle:configuration_change",
  "protectmcp:lifecycle:risk_acceptance",
  "protectmcp:lifecycle:oversight_ruling",
  "protectmcp:lifecycle:code_authorship",
  "protectmcp:acknowledgment",
  "protectmcp:observation",
  "protectmcp:observation:result_bound",
]);

/** Wire versions a verifier accepts (draft §5.2.1): v=2 is recognised for
 * verification, not released for emission. Widening is a registry decision. */
export const RECOGNISED_WIRE_VERSIONS: ReadonlySet<number> = new Set([1, 2]);

/** Capture modes a verifier accepts (draft §5.2.2) */
export const RECOGNISED_MODES: ReadonlySet<string> = new Set(["hash", "payload"]);

/** True for an integer v in RECOGNISED_WIRE_VERSIONS */
export function isRecognisedWireVersion(value: unknown): boolean {
  // A float-preserving parse delivers 1.0 as a RawFloat object, which fails
  // typeof here mirrors Python's `type(value) is int` rejecting a float
  return typeof value === "number" && Number.isInteger(value) && RECOGNISED_WIRE_VERSIONS.has(value);
}

/** True for a string mode in RECOGNISED_MODES */
export function isRecognisedMode(value: unknown): boolean {
  return typeof value === "string" && RECOGNISED_MODES.has(value);
}

/**
 * Closed controls_evaluated key set; mirrors the client false-attestation
 * guard
 */
const ALLOWED_CONTROL_KEYS = new Set([
  "emergency_halt",
  "delegation_scope",
  "quorum",
  "mandate",
  "policy",
  "content_scan",
  "result",
]);

/** Bare 64-hex (no prefix); the quorum attestation_hash form. */
const BARE_SHA256_RE = /^[0-9a-f]{64}$/;

/**
 * Decode standard or url-safe base64, padding-tolerant (mirrors `_b64decode`)
 */
export function b64decode(value: string): Uint8Array {
  let s = value.replace(/-/g, "+").replace(/_/g, "/");
  s += "=".repeat((-s.length % 4 + 4) % 4);
  return new Uint8Array(Buffer.from(s, "base64"));
}

/** A parsed float is a wrapper object here, but a number to Python */
export function isRecord(v: unknown): v is Record<string, unknown> {
  return v !== null && typeof v === "object" && !Array.isArray(v) && !isRawFloatLeaf(v);
}

/**
 * Remap a hosted /verify response into the canonical 3-key envelope; already
 * canonical or non-hosted shapes pass through unchanged (mirrors
 * `normalise_envelope`)
 */
export function normaliseEnvelope(raw: Record<string, unknown>): Record<string, unknown> {
  const sig = raw.signature;
  if (isRecord(sig) && isRecord(raw.payload)) {
    return raw;
  }
  const payload = raw.payload;
  if (!isRecord(payload)) {
    return raw;
  }
  let sigObj = raw.signature_envelope;
  if (!isRecord(sigObj)) {
    if (isRecord(sig)) {
      sigObj = sig;
    } else {
      sigObj = {
        alg: raw.algorithm === undefined ? "ML-DSA-65" : raw.algorithm,
        kid: payload.issuer_id ?? "",
        sig: typeof sig === "string" ? sig : "",
      };
    }
  }
  return {
    payload,
    signature: sigObj,
    anchors: raw.anchors ?? [],
  };
}

/**
 * False-attestation rules for controls_evaluated (mirrors
 * `check_controls_evaluated`)
 */
export function checkControlsEvaluated(
  payload: Record<string, unknown>,
): readonly ["PASS" | "FAIL", string] {
  const ce = payload.controls_evaluated;
  if (ce === undefined || ce === null) {
    return ["PASS", "receipt declares no controls_evaluated block"];
  }
  if (!isRecord(ce)) {
    return ["FAIL", "controls_evaluated must be an object (false_control_attestation_guard)"];
  }
  const unknown = Object.keys(ce)
    .filter((k) => !ALLOWED_CONTROL_KEYS.has(k))
    .sort();
  if (unknown.length > 0) {
    return [
      "FAIL",
      `controls_evaluated keys outside the closed set: ${unknown.join(",")} (false_control_attestation_guard)`,
    ];
  }
  const quorum = ce.quorum;
  if (quorum !== undefined && quorum !== null) {
    const ah = isRecord(quorum) ? quorum.attestation_hash : undefined;
    if (
      !isRecord(quorum) ||
      quorum.fired !== true ||
      typeof ah !== "string" ||
      !BARE_SHA256_RE.test(ah)
    ) {
      return [
        "FAIL",
        "quorum member requires fired=true and a bare 64-hex attestation_hash (false_control_attestation_guard)",
      ];
    }
  }
  const policy = ce.policy;
  if (policy !== undefined && policy !== null) {
    const mc = isRecord(policy) ? policy.matched_count : undefined;
    if (
      !isRecord(policy) ||
      policy.evaluated !== true ||
      typeof mc !== "number" ||
      !Number.isInteger(mc) ||
      mc < 1
    ) {
      return [
        "FAIL",
        "policy member requires evaluated=true and a real matched_count >= 1 (false_control_attestation_guard)",
      ];
    }
  }
  return ["PASS", "controls_evaluated block conforms to the closed key set"];
}

/**
 * Whether the axis rows prove the issuer signed the receipt under a key in good
 * standing; any other receipt could burn a nonce the issuer still uses
 */
export function mayClaimNonce(
  rows: ReadonlyArray<readonly [name: string, result: string, note: string]>,
): boolean {
  const results = new Map(rows.map(([name, result]) => [name, result]));
  const proven = ["signature", "issuer_bind", "key_status"].every(
    (axis) => results.get(axis) === "PASS",
  );
  return proven && results.get("key_binding") !== "FAIL";
}

/** Bound the seen-nonce index against peer-driven growth (mirrors Python) */
export const MAX_NONCE_LENGTH = 256;
export const MAX_NONCE_INDEX_ENTRIES = 10_000;

// Untrusted text is never stored raw; length counts code points as Python does
function nonceKeyRefusal(nonce: unknown, issuer: unknown): string | null {
  if (typeof nonce !== "string") return "nonce is not a string; refused rather than indexed";
  if (typeof issuer !== "string") return "issuer_id is not a string; refused rather than indexed";
  if ([nonce, issuer].some((text) => [...text].length > MAX_NONCE_LENGTH)) {
    return `nonce or issuer_id exceeds ${MAX_NONCE_LENGTH} chars; refused rather than indexed`;
  }
  return null;
}

/**
 * Replay check (draft 5.7): a DIFFERENT receipt with a seen (issuer_id, nonce)
 * fails, the identical one passes; `claim: false` compares but records nothing
 */
export function checkNonce(
  payload: Record<string, unknown>,
  seenNonces?: Set<string>,
  { claim = true }: { claim?: boolean } = {},
): readonly ["PASS" | "FAIL", string] {
  const nonce = payload.nonce;
  if (nonce === undefined || nonce === null || nonce === "") {
    return ["PASS", "receipt declares no nonce; nothing to flag"];
  }
  const issuer = payload.issuer_id === undefined ? "" : payload.issuer_id;
  const refusal = nonceKeyRefusal(nonce, issuer);
  if (refusal !== null) return ["FAIL", refusal];
  if (seenNonces === undefined) {
    return [
      "PASS",
      "nonce present; this surface holds no seen-nonce index, so duplicate_emission_candidate stays false (cloud passthrough axis, draft 10.4)",
    ];
  }
  let identity: string;
  try {
    identity = sha256Hex(asqavJcs(payload));
  } catch {
    const stable = JSON.stringify(payload, Object.keys(payload).sort());
    identity = sha256Hex(new TextEncoder().encode(stable));
  }
  const pair = `${String(issuer)}\u0000${String(nonce)}`;
  const entry = `${pair}\u0000${identity}`;
  if (seenNonces.has(entry)) {
    return ["PASS", "identical receipt re-verified; not a duplicate emission"];
  }
  if (seenNonces.has(pair)) {
    return [
      "FAIL",
      `duplicate nonce ${JSON.stringify(nonce)} under issuer_id ${JSON.stringify(issuer)}: replay candidate (draft 5.7)`,
    ];
  }
  // Evicting an entry would let its replay pass, so a full index refuses
  if (seenNonces.size + 2 > MAX_NONCE_INDEX_ENTRIES) {
    return ["FAIL", "seen-nonce index full, replay not checkable"];
  }
  if (!claim) {
    return [
      "PASS",
      "no duplicate observed; nonce not recorded, because the receipt is not proven to come from its issuer",
    ];
  }
  seenNonces.add(pair);
  seenNonces.add(entry);
  return ["PASS", "nonce recorded in the seen-nonce index; no duplicate observed"];
}

/**
 * Asqav-native structure check; returns `[result, note]` (mirrors
 * `check_structure`)
 */
export function checkStructure(payload: Record<string, unknown>): readonly ["PASS" | "FAIL" | "SKIPPED", string] {
  const missing = REQUIRED_FIELDS.filter((f) => !(f in payload));
  if (missing.length > 0) {
    return ["FAIL", `missing required fields: ${missing.join(",")}`];
  }
  const rt = payload.type;
  // Non-string type is malformed, not an unregistered namespace
  if (typeof rt !== "string") {
    return ["FAIL", `malformed type ${JSON.stringify(rt)}: not a string`];
  }
  // Split per draft anchor type: gap, reserved-unknown, foreign
  if (!ALLOWED_TYPES.has(rt)) {
    if (REGISTRY_NAMESPACES.has(rt)) {
      return ["SKIPPED", `type ${JSON.stringify(rt)} is registered but this verifier does not implement it`];
    }
    if (rt.startsWith("protectmcp:")) {
      return ["FAIL", `unregistered type ${JSON.stringify(rt)}: claims the reserved protectmcp namespace`];
    }
    return ["SKIPPED", `type ${JSON.stringify(rt)} outside the known namespace; profile membership unverifiable, reported not failed`];
  }
  // Absence never reads as v1; an unrecognised v is unverifiable, never guessed
  if (!("v" in payload)) {
    return ["SKIPPED", "no v member: not a Compliance Receipt of this document; absence is not version 1"];
  }
  const v = payload.v;
  if (!isRecognisedWireVersion(v)) {
    return ["SKIPPED", `unsupported wire version ${JSON.stringify(v)}: unverifiable under this document, reported not failed`];
  }
  if (!("mode" in payload)) {
    return ["SKIPPED", "no mode member: not a Compliance Receipt of this document; absence selects no mode"];
  }
  const mode = payload.mode;
  if (!isRecognisedMode(mode)) {
    return ["SKIPPED", `unsupported mode ${JSON.stringify(mode)}: unverifiable under this document, reported not failed`];
  }
  const [ceRes, ceNote] = checkControlsEvaluated(payload);
  if (ceRes === "FAIL") {
    return ["FAIL", ceNote];
  }
  return ["PASS", `required fields present; type ${rt}`];
}

/** A bare kid matching several usable entries names none of them */
export const AMBIGUOUS_KID_NOTE = "ambiguous kid";

// One matcher (mirrors `_match_key`), so key bytes and the key's published
// issuer always come from the same JWKS entry; every usable match is listed
function matchKeys(
  jwks: Record<string, unknown> | null,
  kid: string,
): Array<Record<string, unknown>> {
  const keys = jwks?.keys;
  const out: Array<Record<string, unknown>> = [];
  if (!Array.isArray(keys)) return out;
  for (const k of keys as Array<Record<string, unknown>>) {
    if (k === null || typeof k !== "object") continue;
    if (kid && (kid === k.issuer_id || kid === k.kid)) {
      if (typeof k.public_key !== "string") continue;
      out.push(k);
    }
  }
  return out;
}

// The exact kid names one key; otherwise the one usable fallback match
// (mirrors `_sole_match`, so a shared bare kid names none of its siblings)
function soleMatch(
  jwks: Record<string, unknown> | null,
  kid: string,
): Record<string, unknown> | null {
  const exact = matchKeyById(jwks, kid);
  if (exact !== null) return exact;
  const matches = matchKeys(jwks, kid);
  return matches.length === 1 ? matches[0] : null;
}

// Exact key id (mirrors `_match_key_by_id`): a key id names one key, while the
// issuer match above answers for a whole set.
function matchKeyById(
  jwks: Record<string, unknown> | null,
  kid: string,
): Record<string, unknown> | null {
  const keys = jwks?.keys;
  if (!Array.isArray(keys)) return null;
  for (const k of keys as Array<Record<string, unknown>>) {
    if (k === null || typeof k !== "object") continue;
    if (kid && kid === k.kid) {
      if (typeof k.public_key !== "string") continue;
      return k;
    }
  }
  return null;
}

// An agent key bound to the issuer the receipt claims (mirrors
// `_match_key_by_agent`). agent_id is attacker-controlled, so the key's issuer
// must match the signed bytes
function matchKeyByAgent(
  jwks: Record<string, unknown> | null,
  agentId: unknown,
  issuerId: unknown,
  orgId?: unknown,
): Record<string, unknown> | null {
  const keys = jwks?.keys;
  if (!Array.isArray(keys)) return null;
  for (const k of keys as Array<Record<string, unknown>>) {
    if (k === null || typeof k !== "object") continue;
    if (!(agentId && agentId === k.agent_id)) continue;
    const issuerBound = issuerId && issuerId === k.issuer_id;
    const orgBound = orgId && orgId === k.org_id;
    if (issuerBound || orgBound) {
      if (typeof k.public_key !== "string") continue;
      return k;
    }
  }
  return null;
}

// The signed key_thumbprint names one key in one step (mirrors
// `_match_key_by_thumbprint`), so it outranks every unsigned identifier;
// sibling rows sharing it are narrowed by agent_id, then kid
function matchKeyByThumbprint(
  jwks: Record<string, unknown> | null,
  thumbprint: unknown,
  agentId?: unknown,
  kid?: string,
): Record<string, unknown> | null {
  if (typeof thumbprint !== "string" || !isWellFormedThumbprint(thumbprint)) return null;
  const keys = jwks?.keys;
  if (!Array.isArray(keys)) return null;
  const matches = (keys as Array<Record<string, unknown>>).filter(
    (k) =>
      k !== null &&
      typeof k === "object" &&
      k.key_thumbprint === thumbprint &&
      typeof k.public_key === "string",
  );
  if (matches.length === 0) return null;
  if (matches.length === 1) return matches[0];
  const byAgent = matches.filter((k) => Boolean(agentId) && k.agent_id === agentId);
  const narrowed = byAgent.length > 0 ? byAgent : matches;
  for (const k of narrowed) {
    if (kid && kid === k.kid) return k;
  }
  return narrowed[0];
}

// The first of two identifiers that carries a value. Python falls back on
// falsy, so an empty string is a missing identifier in both languages, not a
// value that suppresses the fallback
export function firstNonEmpty(primary: unknown, fallback: unknown): unknown {
  return primary === undefined || primary === null || primary === "" ? fallback : primary;
}

// The key a receipt verifies against plus its bare-kid ambiguity flag
// (mirrors `_resolve_signing_key`); only signed bytes or an exact kid pick
export function resolveSigningKey(
  jwks: Record<string, unknown> | null,
  query: {
    kid: string;
    agentId?: unknown;
    issuerId?: unknown;
    orgId?: unknown;
    keyThumbprint?: unknown;
  },
): readonly [Record<string, unknown> | null, boolean] {
  const { kid, agentId, issuerId, orgId, keyThumbprint } = query;
  const thumb = matchKeyByThumbprint(jwks, keyThumbprint, agentId, kid);
  if (thumb !== null) return [thumb, false];
  const exact = matchKeyById(jwks, kid);
  if (exact !== null) return [exact, false];
  const agent = matchKeyByAgent(jwks, agentId, issuerId, orgId);
  if (agent !== null) return [agent, false];
  const matches = matchKeys(jwks, kid);
  if (matches.length > 1) return [null, true];
  return [matches[0] ?? null, false];
}

/**
 * The one JWKS entry a receipt's signature is checked against (mirrors
 * `match_signing_key`). Order carries the security: signed key_thumbprint,
 * exact key id, agent bind, bare-kid issuer
 */
export function matchSigningKey(
  jwks: Record<string, unknown> | null,
  kid: string,
  agentId?: unknown,
  issuerId?: unknown,
  orgId?: unknown,
  keyThumbprint?: unknown,
): Record<string, unknown> | null {
  return resolveSigningKey(jwks, { kid, agentId, issuerId, orgId, keyThumbprint })[0];
}

/** Return the issuer id a JWKS entry publishes (mirrors `key_issuer_of`). */
export function keyIssuerOf(entry: Record<string, unknown> | null): string | null {
  return entry !== null && typeof entry.issuer_id === "string" ? entry.issuer_id : null;
}

/** Return the org id a JWKS entry publishes (mirrors `key_org_of`). */
export function keyOrgOf(entry: Record<string, unknown> | null): string | null {
  // A value that is not an org id cannot serve as one, so it reads as
  // unpublished
  return entry !== null && isOrgId(entry.org_id) ? (entry.org_id as string) : null;
}

/** Return the revoked_at a JWKS entry publishes (mirrors `revoked_at_of`). */
export function revokedAtOf(entry: Record<string, unknown> | null): string | null {
  return entry !== null && typeof entry.revoked_at === "string" ? entry.revoked_at : null;
}

/**
 * Return `[publicKeyBytes, status, alg]` for `kid` from a JWKS dict (mirrors
 * `resolve_key`)
 */
export function resolveKey(
  jwks: Record<string, unknown> | null,
  kid: string,
): readonly [Uint8Array | null, string | null, string | null] {
  const k = soleMatch(jwks, kid);
  if (k === null) return [null, null, null];
  return [b64decode(k.public_key as string), (k.status as string) ?? null, (k.alg as string) ?? null];
}

/**
 * Return the issuer id the JWKS publishes for `kid` (mirrors
 * `resolve_key_issuer`)
 */
export function resolveKeyIssuer(jwks: Record<string, unknown> | null, kid: string): string | null {
  const k = soleMatch(jwks, kid);
  return k !== null && typeof k.issuer_id === "string" ? k.issuer_id : null;
}

/**
 * PASS only when the JWKS publishes the verifying key under the claimed issuer,
 * so a signature alone never proves authorship (`check_issuer_binding`)
 */
export function checkIssuerBinding(
  keyIssuerId: string | null,
  claimedIssuerId: unknown,
): readonly [VerifyState, string] {
  if (
    typeof claimedIssuerId === "string" &&
    claimedIssuerId !== "" &&
    keyIssuerId === claimedIssuerId
  ) {
    return ["PASS", `signing key is published under the claimed issuer ${claimedIssuerId}`];
  }
  return [
    "FAIL",
    `signing key is published under issuer ${JSON.stringify(keyIssuerId)}, not the claimed issuer ${JSON.stringify(claimedIssuerId ?? null)}`,
  ];
}

/**
 * Return the JWKS revoked_at for kid if published, else null (mirrors
 * `resolve_revoked_at`)
 */
export function resolveRevokedAt(jwks: Record<string, unknown> | null, kid: string): string | null {
  const k = soleMatch(jwks, kid);
  return k !== null && typeof k.revoked_at === "string" ? k.revoked_at : null;
}

/** Return the JWKS revocation_reason for kid if published, else null. */
export function resolveRevocationReason(jwks: Record<string, unknown> | null, kid: string): string | null {
  const k = soleMatch(jwks, kid);
  return k !== null && typeof k.revocation_reason === "string" ? k.revocation_reason : null;
}
/**
 * Return the org id the JWKS publishes for `kid` (mirrors `resolve_key_org`)
 */
export function resolveKeyOrg(jwks: Record<string, unknown> | null, kid: string): string | null {
  const k = soleMatch(jwks, kid);
  // A value that is not an org id cannot serve as one, so it reads as
  // unpublished
  return k !== null && isOrgId(k.org_id) ? (k.org_id as string) : null;
}

// Same body text as the Python _ORG_ID_RE, which anchors with fullmatch
// instead, since python's $ also matches before a trailing newline and this one
// does not
const ORG_ID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

/**
 * True for a canonical dashed UUID, the only form an org id takes on the wire
 */
function isOrgId(value: unknown): boolean {
  return typeof value === "string" && ORG_ID_RE.test(value);
}

// Hex case carries no meaning in a UUID, so two spellings name one org. Folding
// is limited to org ids, which are ASCII, so both languages fold identically.
function orgKey(value: unknown): unknown {
  return isOrgId(value) ? (value as string).toLowerCase() : value;
}

/**
 * Bind a hash-mode receipt's org_id to the org the JWKS names (mirrors
 * `check_org_binding`)
 */
export function checkOrgBinding(
  keyIssuerId: string | null,
  keyOrgId: string | null,
  claimedOrgId: unknown,
): readonly [VerifyState, string] {
  if (typeof claimedOrgId !== "string" || claimedOrgId === "") {
    return ["FAIL", `receipt org_id is ${JSON.stringify(claimedOrgId ?? null)}, so there is no org to bind`];
  }
  const claimKey = orgKey(claimedOrgId);
  if (claimKey === orgKey(keyOrgId) || claimKey === orgKey(keyIssuerId)) {
    return ["PASS", `signing key is published under the claimed org ${claimedOrgId}`];
  }
  if (keyOrgId === null && !isOrgId(keyIssuerId)) {
    return [
      "SKIPPED",
      `jwks names issuer ${JSON.stringify(keyIssuerId)} for this key, a label rather than an org id, so org ${claimedOrgId} cannot be confirmed offline; publish org_id per key to close this`,
    ];
  }
  return [
    "FAIL",
    `signing key is published under org ${JSON.stringify(keyOrgId ?? keyIssuerId)}, not the claimed ${JSON.stringify(claimedOrgId)}`,
  ];
}

// Python spells these three differently and the note text is read side by side.
function pyStr(v: unknown): string {
  if (v === null || v === undefined) return "None";
  if (v === true) return "True";
  if (v === false) return "False";
  return String(v);
}

// Python's repr, for notes read side by side with the Python half's
// output. Strings carry single quotes there, so JSON.stringify would print a
// different note
function pyRepr(v: unknown): string {
  if (typeof v !== "string") return pyStr(v);
  const body = v.replace(/\\/g, "\\\\");
  // Python switches to double quotes when the text holds a single quote and no
  // double
  if (body.includes("'") && !body.includes('"')) return `"${body}"`;
  return `'${body.replace(/'/g, "\\'")}'`;
}

// Python names the type in the malformed-value notes, so mirror those names.
function pyTypeName(v: unknown): string {
  if (v === null || v === undefined) return "NoneType";
  if (Array.isArray(v)) return "list";
  if (typeof v === "boolean") return "bool";
  if (typeof v === "number") return Number.isInteger(v) ? "int" : "float";
  if (typeof v === "string") return "str";
  if (isRawFloatLeaf(v)) return "float";
  return "dict";
}

// Python truthiness, which differs from JavaScript's for [] and {}.
function pyTruthy(v: unknown): boolean {
  if (v === null || v === undefined || v === false) return false;
  if (typeof v === "number") return v !== 0 && !Number.isNaN(v);
  if (typeof v === "string") return v.length > 0;
  if (Array.isArray(v)) return v.length > 0;
  if (typeof v === "object") return Object.keys(v as object).length > 0;
  return true;
}

// Mirrors base64.b64decode(validate=True): alphabet characters, then at most
// two pads
const B64_STRICT = /^[A-Za-z0-9+/]*={0,2}$/;

/**
 * True when Python's `_safe_b64` accepts `value`. Strict on purpose: an
 * out-of-alphabet character is refused, not dropped, so a forged
 * all-punctuation anchor cannot read as present
 */
function safeB64(value: unknown): boolean {
  if (typeof value !== "string") return false;
  const s = value.replace(/-/g, "+").replace(/_/g, "/");
  const padded = s + "=".repeat(((-s.length % 4) + 4) % 4);
  if (!B64_STRICT.test(padded)) return false;
  // Padding carries no byte, so an all-pad value is not an anchor
  return padded.replace(/=+$/, "").length > 0;
}

// JCS bytes of the two-key {payload, signature} object, the bytes every anchor
// commits to (mirrors `envelope_minus_anchors_jcs`). An export's other
// top-level members were never signed
export function envelopeMinusAnchorsJcs(env: Record<string, unknown>): Uint8Array {
  const committed: Record<string, unknown> = {};
  for (const k of ["payload", "signature"]) {
    if (k in env) committed[k] = env[k];
  }
  return asqavJcs(committed);
}

// ISO 8601 shapes Python's fromisoformat accepts, spelled out so a lenient JS
// date string Python rejects also FAILs. Only an uppercase Z is a zone
// designator
const ISO_STAMP =
  /^(\d{4}-\d{2}-\d{2})(?:[T ](\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?))?(Z|[+-]\d{2}(?::?\d{2})?)?$/;

const DAYS_IN_MONTH = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];

/** True for a real proleptic Gregorian YYYY-MM-DD date (Date.parse rolls these) */
export function isValidCalendarDate(date: string): boolean {
  const m = /^(\d{4})-(\d{2})-(\d{2})$/.exec(date);
  if (m === null) return false;
  const year = Number(m[1]);
  const month = Number(m[2]);
  const day = Number(m[3]);
  if (year < 1 || month < 1 || month > 12 || day < 1) return false;
  const leap = year % 4 === 0 && (year % 100 !== 0 || year % 400 === 0);
  const limit = month === 2 && leap ? 29 : DAYS_IN_MONTH[month - 1];
  return day <= limit;
}

// Python treats a stamp with no zone as UTC, where JS would read it as local
// time. Ranges are checked here because Date.parse accepts hour 24 and Python
// does not
export function parseIsoMs(issuedAt: unknown): number | null {
  if (typeof issuedAt !== "string") return null;
  const m = ISO_STAMP.exec(issuedAt);
  if (m === null) return null;
  const [, date, time, zone] = m;
  if (!isValidCalendarDate(date)) return null;
  if (time !== undefined) {
    const [hh, mm, ss] = time.split(":");
    // Whole seconds only: Number("59.656") > 59 failed the 59th second closed,
    // one second in sixty. Python range-checks a two-digit capture, so this
    // agrees
    const wholeSeconds = (ss ?? "0").split(".")[0];
    if (Number(hh) > 23 || Number(mm) > 59 || Number(wholeSeconds) > 59) return null;
  }
  let tz = zone ?? "Z";
  if (tz !== "Z") {
    const digits = tz.replace(":", "");
    const oh = Number(digits.slice(1, 3));
    const om = digits.length > 3 ? Number(digits.slice(3)) : 0;
    if (oh > 23 || om > 59) return null;
    tz = `${digits[0]}${String(oh).padStart(2, "0")}:${String(om).padStart(2, "0")}`;
  }
  const ms = Date.parse(`${date}T${time ?? "00:00:00"}${tz}`);
  return Number.isNaN(ms) ? null : ms;
}

// The skew bound is one-sided: only a stamp too far ahead of the wall clock
// fails, since a backdated issued_at harms nothing the wall clock can detect
// (mirrors Python)
function skewWithinBound(skewSeconds: number): boolean {
  return skewSeconds <= SKEW_BOUND_SECONDS;
}

/**
 * `issued_at` within the wall-clock bound; returns `[result, note]` (mirrors
 * `check_skew`)
 */
export function checkSkew(issuedAt: unknown, nowMs: number = Date.now()): readonly [VerifyState, string] {
  const ms = parseIsoMs(issuedAt);
  if (ms === null) {
    return ["FAIL", `unparseable issued_at ${JSON.stringify(issuedAt ?? null)}`];
  }
  const skew = (ms - nowMs) / 1000;
  if (!skewWithinBound(skew)) {
    return ["FAIL", `issued_at ${skew.toFixed(0)}s ahead of wall clock (> ${SKEW_BOUND_SECONDS}s)`];
  }
  return ["PASS", `skew ${skew.toFixed(0)}s within bound`];
}

// ---------------------------------------------------------------------------
// Outer copies (mirrors `check_outer_copies`)

/** Plain-text entry members paired with the signed member each must equal. */
const OUTER_TEXT_COPIES: ReadonlyArray<readonly [string, string]> = [
  ["agent_id", "agent_id"],
  ["action_id", "action_id"],
  ["action_type", "action_type"],
  ["receipt_type", "type"],
  ["supersedes", "supersedes"],
];

/** Members with no signed counterpart: listed, never trusted. The withheld
 * flag is one, because no signature covers it. */
const OUTER_UNATTESTED = [
  "signature_id", "capture_topology", "stale_pending", "corrupted", "corruption_message",
  "signed_bytes_withheld",
] as const;

/** Members an entry carries by design. Any other name is a stray: held to
 * the signed member of that name, else listed. */
const OUTER_MEMBERS: ReadonlySet<string> = new Set([
  "payload", "signature", "signature_envelope", "anchors", "signature_id", "agent_id",
  "action_id", "action_type", "algorithm", "signed_at", "compliance_mode",
  "signature_b64", "public_key_b64", "message_b64", "message_sha256",
  "signed_bytes_withheld", "stale_pending", "capture_topology", "corrupted",
  "corruption_message", "receipt_type", "supersedes",
]);

/** Members of the signature object itself; any other is an unsigned extra. */
const SIGNATURE_MEMBERS: ReadonlySet<string> = new Set(["alg", "kid", "sig"]);

/** The hosted /verify response names itself with this top-level type. */
const HOSTED_RESPONSE_TYPE = "signature";

/** Stand-in the digest-only export writes over a signed value it withholds. */
const WITHHELD_MARKER = "withheld: re-export with include_signed_bytes=true for the signed bytes";

/** What each outer member must agree with, for the mismatch note. */
const OUTER_SIGNED_LABEL: Readonly<Record<string, string>> = {
  receipt_type: "type",
  signed_at: "issued_at",
  algorithm: "signature.alg",
  signature: "signature.sig",
  signature_envelope: "signature",
  signature_b64: "signature.sig",
  message_b64: "the canonical signed bytes",
  message_sha256: "the canonical signed bytes",
  public_key_b64: "the verifying key",
  compliance_mode: "the payload",
  "signature.kid": "the verifying key",
  "signature.alg": "the verifying key",
};

/** Export timestamps: date, optional clock, optional zone (none is UTC). */
const INSTANT_RE =
  /^([0-9]{4})-([0-9]{2})-([0-9]{2})(?:[T ]([0-9]{2}):([0-9]{2})(?::([0-9]{2})(?:\.([0-9]+))?)?)?(Z|[+-][0-9]{2}(?::?[0-9]{2})?)?$/;
const STRICT_B64_RE = /^[A-Za-z0-9+/]*={0,2}$/;

/** One outer member against its signed twin, or null with no twin. */
type CopyOutcome = readonly [string, boolean | null];

function hasMember(obj: Record<string, unknown>, key: string): boolean {
  return Object.prototype.hasOwnProperty.call(obj, key);
}

function present(obj: Record<string, unknown>, key: string): boolean {
  return hasMember(obj, key) && obj[key] !== undefined && obj[key] !== null;
}

/** Seconds east of UTC for a zone suffix, null when out of range. */
function zoneShift(zone: string | undefined): number | null {
  if (!zone || zone === "Z") return 0;
  const digits = zone.slice(1).replace(":", "");
  const hours = Number(digits.slice(0, 2));
  const minutes = Number(digits.slice(2, 4) || 0);
  if (hours > 23 || minutes > 59) return null;
  return (hours * 3600 + minutes * 60) * (zone[0] === "+" ? 1 : -1);
}

/** [epoch seconds, microsecond digits] of an export timestamp, else null. */
function instantOf(text: unknown): readonly [number, string] | null {
  const m = typeof text === "string" ? INSTANT_RE.exec(text) : null;
  if (m === null) return null;
  const [y, mo, d, hh, mi, ss] = [1, 2, 3, 4, 5, 6].map((i) => Number(m[i] ?? 0));
  const shift = zoneShift(m[8]);
  if (shift === null || y < 1 || hh > 23 || mi > 59 || ss > 59) return null;
  const date = new Date(0);
  date.setUTCFullYear(y, mo - 1, d);
  date.setUTCHours(hh, mi, ss, 0);
  if (date.getUTCFullYear() !== y || date.getUTCMonth() !== mo - 1 || date.getUTCDate() !== d) return null;
  return [date.getTime() / 1000 - shift, (m[7] ?? "").slice(0, 6).replace(/0+$/, "")];
}

function sameInstant(outer: unknown, signed: unknown): boolean {
  if (typeof outer === "string" && outer === signed) return true;
  const left = instantOf(outer);
  const right = instantOf(signed);
  return left !== null && right !== null && left[0] === right[0] && left[1] === right[1];
}

/** Bytes of a standard or url-safe base64 string, null on anything else. */
function strictB64(value: unknown): Uint8Array | null {
  if (typeof value !== "string") return null;
  let text = value.replace(/-/g, "+").replace(/_/g, "/");
  text += "=".repeat((4 - (text.length % 4)) % 4);
  if (!STRICT_B64_RE.test(text)) return null;
  return new Uint8Array(Buffer.from(text, "base64"));
}

function sameText(outer: unknown, signed: unknown): boolean {
  return typeof outer === "string" && outer === signed;
}

function sameBytes(outer: unknown, expected: Uint8Array): boolean {
  const decoded = strictB64(outer);
  return decoded !== null && Buffer.from(decoded).equals(Buffer.from(expected));
}

/** Equal once canonicalised; an uncanonicalisable value is unequal. */
function sameJson(outer: unknown, signed: unknown): boolean {
  try {
    return Buffer.from(asqavJcs(outer)).equals(Buffer.from(asqavJcs(signed)));
  } catch {
    return false;
  }
}

/** A signed member's value, null when absent or withheld by the export. */
function signedTwin(payload: Record<string, unknown>, name: string): unknown {
  if (!present(payload, name)) return null;
  return payload[name] === WITHHELD_MARKER ? null : payload[name];
}

function textCopyOutcomes(raw: Record<string, unknown>, payload: Record<string, unknown>): CopyOutcome[] {
  const out: CopyOutcome[] = [];
  for (const [outer, signed] of OUTER_TEXT_COPIES) {
    if (!present(raw, outer)) continue;
    const twin = signedTwin(payload, signed);
    out.push([outer, twin === null ? null : sameText(raw[outer], twin)]);
  }
  return out;
}

/** signed_at equals issued_at; an observation may carry context.ts there. When
 * that time is withheld or in a form this check cannot read, the copy is
 * unattested rather than contradicted. */
function timeCopyOutcomes(raw: Record<string, unknown>, payload: Record<string, unknown>): CopyOutcome[] {
  if (!present(raw, "signed_at")) return [];
  const observed = payload.type === "protectmcp:observation";
  const context = payload.context;
  const seen = observed && isRecord(context) && present(context, "ts") ? context.ts : null;
  const signed = [signedTwin(payload, "issued_at"), seen].filter((t) => t !== null);
  if (signed.some((t) => sameInstant(raw.signed_at, t))) return [["signed_at", true]];
  const unreadable = observed && (seen === null || instantOf(seen) === null);
  return [["signed_at", signed.length === 0 || unreadable ? null : false]];
}

/** algorithm and the signature strings against the normalised object. */
function envelopeCopyOutcomes(raw: Record<string, unknown>, sigObj: Record<string, unknown>): CopyOutcome[] {
  const out: CopyOutcome[] = [];
  const twinSig = strictB64(sigObj.sig);
  if (present(raw, "algorithm")) {
    out.push(["algorithm", present(sigObj, "alg") ? sameText(raw.algorithm, sigObj.alg) : null]);
  }
  if (present(raw, "signature_b64")) {
    out.push(["signature_b64", twinSig === null ? null : sameBytes(raw.signature_b64, twinSig)]);
  }
  if (present(raw, "signature") && !isRecord(raw.signature)) {
    out.push(["signature", twinSig === null ? null : sameBytes(raw.signature, twinSig)]);
  }
  if (present(raw, "signature_envelope")) {
    out.push(["signature_envelope", sameJson(raw.signature_envelope, sigObj)]);
  }
  return out;
}

/**
 * The signed-bytes copies and the carried key against what verified.
 * `keyBytes` is the key the signature verified under, null when it did not.
 * The digest and the key are compared only then: before that, msg need not be
 * the signed bytes, so a difference proves nothing.
 */
function byteCopyOutcomes(
  raw: Record<string, unknown>, msg: Uint8Array, keyBytes: Uint8Array | null,
): CopyOutcome[] {
  const out: CopyOutcome[] = [];
  if (present(raw, "message_b64")) out.push(["message_b64", sameBytes(raw.message_b64, msg)]);
  if (present(raw, "message_sha256")) {
    out.push(["message_sha256", keyBytes === null ? null : raw.message_sha256 === sha256Hex(msg)]);
  }
  if (present(raw, "public_key_b64")) {
    out.push(["public_key_b64", keyBytes === null ? null : sameBytes(raw.public_key_b64, keyBytes)]);
  }
  return out;
}

/** A member named like a signed member must equal it; other names have no
 * twin. The hosted type "signature" is no receipt type. */
function strayOutcome(value: unknown, payload: Record<string, unknown>, name: string): boolean | null {
  const twin = signedTwin(payload, name);
  if (twin === null || (name === "type" && value === HOSTED_RESPONSE_TYPE)) return null;
  return sameJson(value, twin);
}

/** Top-level strays, then extras inside the signature object. */
function strayOutcomes(
  raw: Record<string, unknown>, payload: Record<string, unknown>, sigObj: Record<string, unknown>,
): CopyOutcome[] {
  const top = Object.keys(raw).filter((k) => !OUTER_MEMBERS.has(k) && present(raw, k)).sort();
  const extra = Object.keys(sigObj).filter((k) => !SIGNATURE_MEMBERS.has(k) && present(sigObj, k)).sort();
  return [
    ...top.map((k): CopyOutcome => [k, strayOutcome(raw[k], payload, k)]),
    ...extra.map((k): CopyOutcome => [`signature.${k}`, strayOutcome(sigObj[k], payload, k)]),
  ];
}

/** Fields a flat hash-mode receipt signs; its other members are unsigned. */
export const FLAT_SIGNED: ReadonlySet<string> = new Set([
  "v", "mode", "hash", "hash_algo", "metadata", "server_timestamp", "action_id",
  "agent_id", "org_id", "policy_digest", "policy_decision", "previous_receipt_hash",
]);

/** Outcome fields a flat receipt signs only when the request set them. */
export const FLAT_SIGNED_OPTIONAL: readonly string[] = ["result_digest", "action_ref", "invocation_ref"];

/** Framing a flat receipt's checks read: algorithm and anchors. */
const FLAT_FRAMING: ReadonlySet<string> = new Set(["anchors", "algorithm"]);

/** A flat hash-mode receipt: mode=hash, no payload object, a signature. */
function isFlatHashReceipt(raw: Record<string, unknown>): boolean {
  if (raw.mode !== "hash" || isRecord(raw.payload)) return false;
  return pyTruthy(raw.signature_b64) || pyTruthy(raw.signature);
}

/** The signature string that verified, or a string with its bytes. */
function flatSignatureUsed(raw: Record<string, unknown>, name: string): boolean {
  const source = pyTruthy(raw.signature_b64) ? "signature_b64" : "signature";
  if (typeof raw[name] !== "string" || typeof raw[source] !== "string") return false;
  const verified = strictB64(raw[source]);
  return name === source || (verified !== null && sameBytes(raw[name], verified));
}

/** Signed, framing, the verified signature, or the verifying kid. */
function flatMemberBound(
  raw: Record<string, unknown>, name: string, keyBytes: Uint8Array | null, keyKid: string | null,
): boolean {
  if (FLAT_SIGNED.has(name) || FLAT_SIGNED_OPTIONAL.includes(name) || FLAT_FRAMING.has(name)) return true;
  if (name === "signature_b64" || name === "signature") return flatSignatureUsed(raw, name);
  return name === "key_id" && keyBytes !== null && typeof keyKid === "string" && raw[name] === keyKid;
}

/** A flat receipt has no copies; list the members it does not sign. */
function flatOuterNote(
  raw: Record<string, unknown>, keyBytes: Uint8Array | null, keyKid: string | null,
): readonly ["PASS", string] {
  const names = Object.keys(raw)
    .filter((k) => present(raw, k) && !flatMemberBound(raw, k, keyBytes, keyKid))
    .sort();
  if (names.length === 0) return ["PASS", "no outer copies carried; the signed payload is the whole receipt"];
  return ["PASS", `not signed, do not rely on: ${names.join(", ")}`];
}

/** The upper-case algorithm name; EdDSA is the JOSE name of Ed25519 here. */
function algName(alg: string): string {
  return alg.toUpperCase() === "EDDSA" ? "ED25519" : alg.toUpperCase();
}

// True when `kid` names published keys and none of them is `verifying`
function namesAnotherKey(jwks: Record<string, unknown> | null, kid: string, verifying: Uint8Array | null): boolean {
  const keys = Array.isArray(jwks?.keys) ? jwks.keys.filter(isRecord) : [];
  const named = keys.filter((k) => k.kid === kid || k.issuer_id === kid);
  const expected = Buffer.from(verifying ?? []);
  const isVerifying = (k: Record<string, unknown>) =>
    typeof k.public_key === "string" && Buffer.from(b64decode(k.public_key)).equals(expected);
  return named.length > 0 && !named.some(isVerifying);
}

// signature.kid and signature.alg against the published key that verified;
// a missing or unknown kid is listed, since agent resolution verifies it
function keyNameOutcomes(
  payload: Record<string, unknown>, sigObj: Record<string, unknown>, signer: Record<string, unknown> | null,
  verifying: Uint8Array | null, jwks: Record<string, unknown> | null,
): CopyOutcome[] {
  if (signer === null) return [];
  const out: CopyOutcome[] = [];
  const { kid, alg } = sigObj;
  if (kid === undefined || kid === null || kid === "") {
    out.push(["signature.kid", null]);
  } else if (typeof kid !== "string") {
    out.push(["signature.kid", false]);
  } else if (![signer.kid, signer.issuer_id, payload.issuer_id].includes(kid)) {
    out.push(["signature.kid", namesAnotherKey(jwks, kid, verifying) ? false : null]);
  }
  if (alg !== undefined && typeof signer.alg === "string") {
    if (typeof alg !== "string" || algName(alg) !== algName(signer.alg)) out.push(["signature.alg", false]);
  }
  return out;
}

function outerCopyOutcomes(
  raw: Record<string, unknown>, payload: Record<string, unknown>,
  sigObj: Record<string, unknown>, msg: Uint8Array, keyBytes: Uint8Array | null,
  signer: Record<string, unknown> | null, jwks: Record<string, unknown> | null,
): CopyOutcome[] {
  const out = [
    ...textCopyOutcomes(raw, payload), ...timeCopyOutcomes(raw, payload),
    ...envelopeCopyOutcomes(raw, sigObj), ...byteCopyOutcomes(raw, msg, keyBytes),
  ];
  if (hasMember(raw, "compliance_mode")) out.push(["compliance_mode", raw.compliance_mode === true]);
  out.push(...keyNameOutcomes(payload, sigObj, signer, keyBytes, jwks));
  return [...out, ...strayOutcomes(raw, payload, sigObj)];
}

function signedLabel(member: string): string {
  if (hasMember(OUTER_SIGNED_LABEL, member)) return OUTER_SIGNED_LABEL[member];
  return member.startsWith("signature.") ? member.slice("signature.".length) : member;
}

function outerCopyNote(outcomes: CopyOutcome[], raw: Record<string, unknown>): readonly ["PASS" | "FAIL", string] {
  const bad = outcomes.filter(([, ok]) => ok === false).map(([m]) => m);
  const unattested = outcomes.filter(([, ok]) => ok === null).map(([m]) => m);
  unattested.push(...OUTER_UNATTESTED.filter((m) => hasMember(raw, m)));
  if (bad.length > 0) {
    const named = bad.map((m) => `${m} (signed: ${signedLabel(m)})`).join(", ");
    return ["FAIL", `outer copies disagree with the signed payload: ${named}; rely on the signed payload, not on the copies`];
  }
  const agreed = outcomes.filter(([, ok]) => ok === true).map(([m]) => m);
  const parts: string[] = [];
  if (agreed.length > 0) {
    parts.push(`outer copies agree with the signed payload: ${agreed.join(", ")}`);
  }
  if (unattested.length > 0) {
    parts.push(`not signed, do not rely on: ${unattested.join(", ")}`);
  }
  if (unattested.includes("signature.kid")) parts.push(SDK_CONSTANTS.KID_NOT_COVERED_NOTE);
  return ["PASS", parts.join("; ") || "no outer copies carried; the signed payload is the whole receipt"];
}

/**
 * Compare the plain copies an exported entry carries with the signed values
 * they restate (mirrors `check_outer_copies`). No signature covers a copy, so
 * any disagreement FAILs and the verdict is unverified with class invalid. A
 * member with no signed counterpart is listed, never trusted. `raw` is the
 * entry as received, `msg` the canonical signed bytes, `keyBytes` the key the
 * signature verified under (null when it did not verify). The signature copies
 * are weighed against the normalised signature object, the one the signature
 * axis used. A flat hash-mode receipt lists the members it does not sign,
 * including a `key_id` other than `keyKid`, the kid of the key that verified.
 */
export function checkOuterCopies(
  raw: Record<string, unknown>, msg: Uint8Array, keyBytes: Uint8Array | null = null, keyKid: string | null = null,
  signer: Record<string, unknown> | null = null, jwks: Record<string, unknown> | null = null,
): readonly ["PASS" | "FAIL", string] {
  const payload = raw.payload;
  if (!isRecord(payload)) {
    if (isFlatHashReceipt(raw)) return flatOuterNote(raw, keyBytes, keyKid);
    return ["PASS", "no signed payload object; no outer copies compared"];
  }
  const sigObj = normaliseEnvelope(raw).signature;
  const signature = isRecord(sigObj) ? sigObj : {};
  return outerCopyNote(outerCopyOutcomes(raw, payload, signature, msg, keyBytes, signer, jwks), raw);
}

// True once the signed expiry sits in the past (mirrors signature_expired). A
// negative delta from the wall clock, so the verdict never depends on which
// verifier runs
function expiryLapsed(deltaSeconds: number): boolean {
  return deltaSeconds < 0;
}

/**
 * Axis-only expiry flag, mirrors the hosted signature_expired label; never
 * folds the verdict (426)
 */
export function checkExpiry(payload: unknown, nowMs: number = Date.now()): readonly [VerifyState, string] {
  if (!isRecord(payload) || !("expires_at" in payload)) {
    return ["PASS", "receipt declares no expiry"];
  }
  const raw = payload.expires_at;
  const ms = parseIsoMs(raw);
  if (ms === null) {
    return ["FAIL", `unreadable expires_at ${pyRepr(raw)}; refused rather than read as no expiry`];
  }
  const delta = (ms - nowMs) / 1000;
  if (expiryLapsed(delta)) {
    return ["FAIL", `expires_at ${pyStr(raw)} lapsed ${(-delta).toFixed(0)}s ago`];
  }
  return ["PASS", `expires_at ${pyStr(raw)} is ${delta.toFixed(0)}s ahead`];
}

/**
 * Report which envelope each anchor binds (mirrors `check_anchors`). This shim
 * runs no ASN.1/CMS or ots evaluation, so it never returns PASS and never
 * returns `invalid` - use Python for that
 */
export function checkAnchors(envelope: Record<string, unknown>): readonly [VerifyState, string] {
  const anchors = envelope.anchors;
  if (anchors === null || anchors === undefined) {
    return ["SKIPPED", "no anchors on this receipt"];
  }
  if (!Array.isArray(anchors)) {
    return ["FAIL", `anchors field is not a list (got ${pyTypeName(anchors)})`];
  }
  if (anchors.length === 0) {
    return ["SKIPPED", "no anchors on this receipt"];
  }
  let bound: string;
  try {
    bound = sha256Hex(envelopeMinusAnchorsJcs(envelope));
  } catch {
    // Defense in depth: core's depth gate should already have rejected this.
    return ["FAIL", "envelope too deeply nested to canonicalise for anchor binding"];
  }
  const lines = [`anchors bind envelope digest sha256:${bound.slice(0, 16)}..`];
  let sawInvalid = false;
  let sawUnverifiable = false;
  for (const a of anchors as unknown[]) {
    if (a === null || typeof a !== "object" || Array.isArray(a)) {
      sawInvalid = true;
      lines.push(`    - malformed anchor entry (got ${pyTypeName(a)}, expected an object)`);
      continue;
    }
    const entry = a as Record<string, unknown>;
    const atype = "type" in entry ? entry.type : "?";
    const val = entry.value;
    const ok = pyTruthy(val) && safeB64(val);
    if (!ok) {
      sawInvalid = true;
      lines.push(`    - ${pyStr(atype)}: value MISSING or malformed`);
      continue;
    }
    const status = entry.status;
    if (status === "pending" || status === "failed") {
      // A declared non-anchored status is never a trusted anchor (draft rule).
      sawUnverifiable = true;
      lines.push(`    - ${pyStr(atype)}: value present, base64-ok; status ${status}, not an anchored proof`);
      continue;
    }
    sawUnverifiable = true;
    const detail =
      atype === "rfc3161"
        ? "offline RFC3161 check did not complete"
        : atype === "opentimestamps"
          ? "offline OpenTimestamps check did not complete"
          : "no offline verifier for this anchor type";
    lines.push(`    - ${pyStr(atype)}: value present, base64-ok; unverifiable (${detail})`);
  }
  if (sawInvalid) {
    return ["FAIL", lines.join("; ")];
  }
  // No PASS branch: every shape-valid entry above is unverifiable here.
  return ["SKIPPED", lines.join("; ")];
}

// Mirrors Python REVOKED_KEY_STATUSES; receipts from these keys must not PASS
// offline
export const REVOKED_KEY_STATUSES: ReadonlySet<string> = new Set(["revoked", "suspended", "compromised"]);

/** True when a number at any depth is NaN or infinite; no recursion. */
export function hasNonFinite(value: unknown): boolean {
  const pending: unknown[] = [value];
  while (pending.length > 0) {
    const current = pending.pop();
    if (typeof current === "number" && !Number.isFinite(current)) return true;
    if (typeof current === "object" && current !== null) {
      for (const item of Object.values(current)) pending.push(item);
    }
  }
  return false;
}

/** The effective key state; compromise wins over any other label. */
export function keyStatusKind(status: string | null, revocationReason: string | null = null): string {
  const s = (typeof status === "string" ? status : "").toLowerCase();
  const reason = typeof revocationReason === "string" ? revocationReason.toLowerCase() : "";
  return s === "compromised" || reason === "compromised" ? "compromised" : s;
}

// Gate on the key's JWKS status (mirrors `check_key_status`). Without a trusted
// anchor issued_at is self-attested and backdateable, so downgrade to SKIPPED
export function checkKeyStatus(
  status: string | null,
  issuedAt: string,
  revokedAt: string | null,
  hasTrustedAnchor: boolean,
  revocationReason: string | null = null,
): readonly [VerifyState, string] {
  const s = (typeof status === "string" ? status : "").toLowerCase();
  const kind = keyStatusKind(status, revocationReason);
  if (kind === "compromised") {
    return ["FAIL", `signing key compromised at ${revokedAt ?? "an unpublished time"}; a compromised key never verifies`];
  }
  if (s === "decommissioned") {
    return ["SKIPPED", `signing key decommissioned; issuance at ${issuedAt} cannot be placed against retirement`];
  }
  if (s === "" || s === "unknown") {
    return ["SKIPPED", "signing key status unknown; cannot confirm the key was active"];
  }
  if (!REVOKED_KEY_STATUSES.has(s)) {
    return ["PASS", `signing key status ${JSON.stringify(status)} is active`];
  }
  if (revokedAt) {
    try {
      // Pinned grammar, not `new Date`: the basic form parses nowhere now, so
      // one stamp draws one verdict on every engine (mirrors check_key_status)
      const rev = parseIsoMs(revokedAt);
      const iss = parseIsoMs(issuedAt);
      if (rev === null || iss === null) {
        return ["FAIL", `signing key status ${JSON.stringify(status)}; unparseable revoked_at/issued_at`];
      }
      if (rev <= iss) {
        return ["FAIL", `signing key ${kind} at ${revokedAt} on/before issuance ${issuedAt}`];
      }
      if (!hasTrustedAnchor) {
        return ["SKIPPED", `signing key ${kind} at ${revokedAt}; issued_at ${issuedAt} is self-attested, no anchor proves pre-revocation timing`];
      }
      return ["PASS", `signing key ${kind} at ${revokedAt}, after issuance ${issuedAt}`];
    } catch {
      return ["FAIL", `signing key status ${JSON.stringify(status)}; unparseable revoked_at/issued_at`];
    }
  }
  return [
    "SKIPPED",
    `signing key status ${JSON.stringify(status)}; no revoked_at published, cannot place issuance relative to revocation`,
  ];
}

// RFC 7638 JWK Thumbprint over an ML-DSA (AKP) public key. A
// port of `thumbprint_for_key`; the shared axis-parity vectors hold the two
// copies together

/** draft-ietf-cose-dilithium key type for ML-DSA key pairs. */
export const AKP_KTY = "AKP";

/**
 * The only well-formed key_thumbprint shape; anything else is refused, not
 * compared
 */
const THUMBPRINT_RE = /^sha256:[0-9a-f]{64}$/;

// FIPS 204 public-key widths in bytes, fixed by the standard. A KMS-backed
// agent publishes a PEM where a raw key would sit, so width is what separates
// the two
const ML_DSA_PUBLIC_KEY_BYTES: Record<string, number> = {
  "ML-DSA-44": 1312,
  "ML-DSA-65": 1952,
  "ML-DSA-87": 2592,
};

/** base64url with padding stripped - the encoding RFC 7638 `pub` requires. */
export function b64urlNoPad(data: Uint8Array): string {
  return Buffer.from(data).toString("base64").replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}

/**
 * True when these bytes are a raw ML-DSA public key of the width `alg` fixes
 */
export function isAkpPublicKey(alg: unknown, publicKey: Uint8Array | null): boolean {
  if (!publicKey || publicKey.length === 0 || typeof alg !== "string") return false;
  const expected = ML_DSA_PUBLIC_KEY_BYTES[alg];
  return expected !== undefined && publicKey.length === expected;
}

/** True for a `sha256:<64 lowercase hex>` string, the only comparable form. */
export function isWellFormedThumbprint(value: unknown): boolean {
  return typeof value === "string" && THUMBPRINT_RE.test(value);
}

/**
 * Build the required-members-only AKP JWK the thumbprint is taken over. `pub`
 * is base64url WITHOUT padding; thumbprinting the directory's standard-base64
 * alphabet yields an irreproducible digest
 */
export function akpJwk(alg: string, publicKey: Uint8Array): Record<string, string> {
  if (!alg) throw new Error("alg is required to build an AKP JWK");
  if (!publicKey || publicKey.length === 0) throw new Error("public_key is required to build an AKP JWK");
  return { alg, kty: AKP_KTY, pub: b64urlNoPad(publicKey) };
}

/**
 * Return `sha256:<hex>` for a JWK already reduced to its required
 * members. Sorting is what RFC 7638 section 3 calls for, so member order cannot
 * change the digest
 */
export function jwkThumbprint(jwk: Record<string, string>): string {
  const canonical = `{${Object.keys(jwk)
    .sort()
    .map((k) => `${JSON.stringify(k)}:${JSON.stringify(jwk[k])}`)
    .join(",")}}`;
  return `sha256:${sha256Hex(new TextEncoder().encode(canonical))}`;
}

/** The profile's key_thumbprint value for one ML-DSA public key. */
export function thumbprintForKey(alg: string, publicKey: Uint8Array): string {
  return jwkThumbprint(akpJwk(alg, publicKey));
}

/**
 * Recompute the signed key_thumbprint from the resolved key and compare; a
 * mismatch is a proven binding break. Absence PASSes as the legacy case, but an
 * unrecomputable binding SKIPs and blocks
 */
export function checkKeyBinding(
  payload: unknown,
  alg: unknown,
  publicKey: Uint8Array | null,
): readonly [VerifyState, string] {
  if (!isRecord(payload)) return ["PASS", "no signed payload; binding not checked"];
  const claimed = payload.key_thumbprint;
  if (claimed === undefined || claimed === null) {
    return ["PASS", "receipt binds no key_thumbprint; binding not checked"];
  }
  if (!isWellFormedThumbprint(claimed)) {
    return ["FAIL", `key_thumbprint ${pyRepr(claimed)} is not sha256:<64 lowercase hex>`];
  }
  if (!publicKey || publicKey.length === 0) {
    return ["SKIPPED", "no signing key resolved, so the bound key_thumbprint cannot be recomputed"];
  }
  if (!isAkpPublicKey(alg, publicKey)) {
    // A KMS-backed row publishes a PEM in this column, and a PEM is not the key
    // material an AKP `pub` carries, so the digest is not reconstructible here
    return [
      "SKIPPED",
      "resolved key is not raw ML-DSA material, so the bound key_thumbprint cannot be recomputed",
    ];
  }
  const actual = thumbprintForKey(alg as string, publicKey);
  if (actual === claimed) {
    return ["PASS", `key_thumbprint rederives from the resolved ${alg as string} key`];
  }
  return ["FAIL", `key_substituted: receipt binds ${claimed}, resolved key computes ${actual}`];
}

// Receipt-internal integrity: payload_digest vs the carried context, and a
// claimed counterparty binding. Ports of check_payload_digest /
// check_counterparty_binding

const LOWER_HEX_64 = /^[0-9a-f]{64}$/;

/**
 * Recompute payload_digest from the context carried in the same receipt; the
 * two disagreeing means one is a lie. Absence PASSes: hash mode carries no
 * context and redaction may drop it
 */
export function checkPayloadDigest(payload: unknown): readonly [VerifyState, string, string] {
  if (!isRecord(payload)) return ["PASS", "no signed payload; no digest to recompute", "evaluated"];
  const digest = payload.payload_digest;
  if (digest === undefined || digest === null) {
    return ["PASS", "receipt binds no payload_digest; nothing to recompute", "not_applicable"];
  }
  if (!isRecord(digest)) {
    return ["FAIL", `payload_digest is ${pyTypeName(digest)}, not an object`, "evaluated"];
  }
  const claimed = digest.hash;
  if (typeof claimed !== "string" || !LOWER_HEX_64.test(claimed)) {
    return ["FAIL", `payload_digest.hash ${pyRepr(claimed)} is not 64 lowercase hex`, "evaluated"];
  }
  const claimedSize = digest.size;
  // Absence stays allowed; a present null is malformed, not a missing length
  if (
    claimedSize !== undefined &&
    (typeof claimedSize !== "number" || !Number.isInteger(claimedSize) || claimedSize < 0)
  ) {
    return [
      "FAIL",
      `payload_digest.size ${pyRepr(claimedSize)} is not a non-negative integer`,
      "evaluated",
    ];
  }
  if (payload.context === undefined || payload.context === null) {
    return ["PASS", "no context carried; payload_digest not recomputable here", "not_applicable"];
  }
  const algo = (payload as Record<string, unknown>).hash_algo;
  if (algo !== undefined && (typeof algo !== "string" || algo.trim().toLowerCase() !== "sha256")) {
    return ["SKIPPED", "keyed payload_digest needs holder key material to recompute; recorded as unverifiable, never a mismatch", "evaluated"];
  }
  let encoded: Uint8Array;
  try {
    encoded = asqavJcs(payload.context);
  } catch {
    return [
      "SKIPPED",
      "context is not canonicalisable, so payload_digest cannot be recomputed",
      "evaluated",
    ];
  }
  const actual = sha256Hex(encoded);
  if (actual !== claimed) {
    return [
      "FAIL",
      `payload_digest_mismatch: receipt binds ${claimed.slice(0, 16)}.., ` +
        `its own context hashes to ${actual.slice(0, 16)}..`,
      "evaluated",
    ];
  }
  if (claimedSize !== undefined && claimedSize !== null && claimedSize !== encoded.length) {
    return [
      "FAIL",
      `payload_digest_mismatch: size claims ${claimedSize}, ` +
        `canonical context is ${encoded.length} bytes`,
      "evaluated",
    ];
  }
  return [
    "PASS",
    `payload_digest rederives from the carried context (${encoded.length} bytes)`,
    "evaluated",
  ];
}

/**
 * Weigh a claimed cross-agent binding instead of letting it ride
 * unchecked. Absence PASSes, an unresolvable claim SKIPs and blocks, and
 * malformed or mismatched FAILs
 */
export function counterpartyEnvelopeHash(originator: unknown): string {
  if (!isRecord(originator)) throw new Error("originating envelope is unavailable");
  const signature = originator.signature;
  if (!isRecord(originator.payload) || !isRecord(signature) ||
      ["alg", "kid", "sig"].some(key => typeof signature[key] !== "string" || !signature[key])) {
    throw new Error("originating signing bytes are unavailable");
  }
  const projection = { payload: originator.payload, signature };
  if (exceedsDepth(projection, 200)) throw new Error("originating nesting exceeds 200 levels");
  return Buffer.from(sha256Hex(asqavJcs(projection)), "hex").toString("base64");
}

export function boundCounterpartyKid(kid: unknown, signingKid: unknown, signingIssuer: unknown): unknown {
  return typeof kid === "string" && (kid === signingKid || kid === signingIssuer) ? kid : null;
}

const PROFILE_FAULTS: Record<ProfileFault, readonly [VerifyState, string]> = {
  profile_unsupported: ["SKIPPED", "profile_unsupported: the signed profile version is unsupported"],
  unknown_member: ["FAIL", "counterparty_binding carries a member this verifier does not implement"],
  terms_unpaired: ["FAIL", "counterparty_binding terms and terms_digest must travel together"],
  terms_unencodable: ["FAIL", "counterparty_binding terms are not canonically encodable"],
  terms_mismatch: ["FAIL", "counterparty_terms_mismatch: terms_digest does not recompute over terms"],
};

export function checkCounterpartyBinding(
  payload: unknown,
  originator?: unknown,
  acknowledgingKid?: unknown,
): readonly [VerifyState, string] {
  if (!isRecord(payload)) return ["PASS", "no signed payload; no counterparty binding to check"];
  const cpb = payload.counterparty_binding;
  if (!Object.hasOwn(payload, "counterparty_binding")) {
    return ["PASS", "no counterparty binding; content is unilaterally asserted"];
  }
  if (!isRecord(cpb)) {
    return ["FAIL", `counterparty_binding is ${pyTypeName(cpb)}, not an object`];
  }
  if (!Object.hasOwn(cpb, "scope")) {
    return ["SKIPPED", "legacy_scope: the signed binding omits its digest scope"];
  }
  if (cpb.scope !== "envelope_minus_anchors") {
    return ["SKIPPED", "unrecognised_scope: the signed digest scope is unsupported"];
  }
  const fault = profileFault(cpb);
  if (fault !== null) return PROFILE_FAULTS[fault];
  const receiptRef = cpb.receipt_ref;
  const envelopeHash = cpb.envelope_hash;
  if (typeof receiptRef !== "string" || receiptRef.length === 0) {
    return ["FAIL", "counterparty_binding.receipt_ref missing or not a string"];
  }
  if (typeof envelopeHash !== "string" || envelopeHash.length === 0) {
    return ["FAIL", "counterparty_binding.envelope_hash missing or not a string"];
  }
  let raw: Buffer;
  try {
    raw = Buffer.from(envelopeHash, "base64");
    if (!/^[A-Za-z0-9+/_-]+={0,2}$/.test(envelopeHash) || (envelopeHash.includes("=") && envelopeHash.length % 4 !== 0)) {
      return ["FAIL", `counterparty_binding.envelope_hash ${pyRepr(envelopeHash)} is not base64`];
    }
  } catch {
    return ["FAIL", `counterparty_binding.envelope_hash ${pyRepr(envelopeHash)} is not base64`];
  }
  if (raw.length !== 32) {
    return [
      "FAIL",
      `counterparty_binding.envelope_hash decodes to ${raw.length} bytes, not a sha-256`,
    ];
  }
  const expectAckFrom = cpb.expect_ack_from;
  if (expectAckFrom !== undefined && expectAckFrom !== null && typeof expectAckFrom !== "string") {
    return ["FAIL", "counterparty_binding.expect_ack_from is not a string"];
  }
  if (cpb.transport_label != null && typeof cpb.transport_label !== "string") {
    return ["FAIL", "counterparty_binding.transport_label is not a string"];
  }
  if (!isRecord(originator)) {
    return [
      "SKIPPED",
      `unresolved: counterparty binding claims ${receiptRef}; no originating receipt supplied, ` +
        "so the corroboration is unchecked",
    ];
  }
  let actual: string;
  try {
    actual = counterpartyEnvelopeHash(originator);
  } catch {
    return ["SKIPPED", "unresolved: exact originating canonical bytes are unavailable"];
  }
  if (!Buffer.from(actual, "base64").equals(raw)) {
    return [
      "FAIL",
      `counterparty_mismatch: binding commits ${envelopeHash.slice(0, 16)}.., ` +
        `supplied originator hashes to ${actual.slice(0, 16)}..`,
    ];
  }
  if (
    expectAckFrom !== undefined &&
    expectAckFrom !== null &&
    (acknowledgingKid === undefined ? payload.issuer_id : acknowledgingKid) !== expectAckFrom
  ) {
    return [
      "FAIL",
      `kid_mismatch: binding expects an acknowledgment from ${expectAckFrom}, ` +
        `this receipt names signature.kid ${pyRepr(acknowledgingKid === undefined ? payload.issuer_id : acknowledgingKid)}`,
    ];
  }
  return ["PASS", `counterparty binding rederives from the supplied ${receiptRef}`];
}
