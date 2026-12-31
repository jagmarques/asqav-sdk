/**
 * asqav - AI agent governance. Thin TypeScript SDK for asqav.com; all ML-DSA
 * cryptography happens server-side. See the README for the quick start.
 */

import { createHash, createHmac } from "node:crypto";
import SDK_CONSTANTS from "../../python/src/asqav/sdk_constants.json";
import {
  SUPPORTED_ALGORITHMS,
  isSupportedAlgorithm,
  type SupportedAlgorithm,
} from "./algorithms.js";
import { canonicalizeAction } from "./canonicalize.js";
import { _dispatchAfter, _dispatchBefore } from "./hooks.js";
import { canonicalJson, toJsonSafeResult } from "./jcs.js";
import { hasLoneSurrogate, utf8Bytes } from "./verifier/canonical.js";
import { type Mode, resolveMode } from "./mode.js";
import {
  type ContextSchema,
  type ContextSchemaField,
  type ContextSchemaFieldType,
  ValidationError,
  normalizeContext,
  validateContextSchema,
} from "./schema.js";
import { runDetectors } from "./detectors.js";
import { globMatches } from "./ruleMatch.js";
import { userAgentHeaders } from "./userAgent.js";
import { deriveChainHash } from "./replay.js";
import { resolveApiBase, resolveApiKey } from "./credentials.js";
import { isAllowedServiceUrl, isSameOrigin, pathSegment } from "./httpSafety.js";

export { SDK_VERSION, USER_AGENT, userAgentHeaders } from "./userAgent.js";

// Acceptor-side admission control for an inbound peer receipt (B15)
export { DEFAULT_RECEIPT_HEADER, acceptorMiddleware, checkPeerReceipt, encodeReceiptHeader } from "./acceptor.js";
export type {
  AcceptorDecision,
  AcceptorMiddlewareOptions,
  AcceptorRule,
  CheckPeerReceiptOptions,
} from "./acceptor.js";

/**
 * Allowed values for `receiptType` per the IETF Compliance Receipts profile
 */
export const RECEIPT_TYPE_NAMESPACE = [
  "protectmcp:decision",
  "protectmcp:restraint",
  "protectmcp:lifecycle",
  "protectmcp:lifecycle:configuration_change",
  // risk-acceptance / exception receipt; no-policy lifecycle opt-out.
  "protectmcp:lifecycle:risk_acceptance",
  // code-authorship receipt; producer-asserted record of who authored a code
  // change
  "protectmcp:lifecycle:code_authorship",
  "protectmcp:acknowledgment",
  "protectmcp:observation",
  // observation receipts with a result_digest use the :result_bound suffix for
  // auditor indexing
  "protectmcp:observation:result_bound",
] as const;
export type ReceiptType = (typeof RECEIPT_TYPE_NAMESPACE)[number];

/** Docs page anchoring the risk-acceptance validation errors (rule 3.9). */
export const RISK_ACCEPTANCE_DOCS_URL = SDK_CONSTANTS.RISK_ACCEPTANCE_DOCS_URL;

/** Docs page anchoring the code-authorship validation errors (rule 3.9). */
export const CODE_AUTHORSHIP_DOCS_URL = SDK_CONSTANTS.CODE_AUTHORSHIP_DOCS_URL;

/** Closed vocabulary for code_authorship `changeClass`. Mirrors the cloud
 * SignRequest closed set; anything outside is rejected client-side. */
export const CODE_AUTHORSHIP_CHANGE_CLASS_NAMESPACE = [
  "read",
  "write",
  "delete",
  "execute",
  "deploy",
] as const;

/** Receipt type emitted by an acknowledging agent (B) over an originating
 * receipt; the binding object travels on B's signed payload. */
export const ACKNOWLEDGMENT_RECEIPT_TYPE = "protectmcp:acknowledgment" as const;

/**
 * DORA RTS JC 2024-33 Annex II field 3.23 canonical incident classification:
 * six values, the only tokens the cloud accepts
 */
export const DORA_INCIDENT_CLASS_NAMESPACE = [
  "cybersecurity_related",
  "process_failure",
  "system_failure",
  "external_event",
  "payment_related",
  "other",
] as const;
export type DoraIncidentClass = (typeof DORA_INCIDENT_CLASS_NAMESPACE)[number];

/** HIPAA Security Rule (45 CFR 164.304) canonical incident classification, so a
 * Covered Entity can emit a HIPAA token without falling back to DORA. */
export const HIPAA_INCIDENT_CLASS_NAMESPACE = [
  "hipaa_security_incident",
] as const;
export type HipaaIncidentClass = (typeof HIPAA_INCIDENT_CLASS_NAMESPACE)[number];

/**
 * Union of every canonical incident_class token the SDK accepts. The cloud's
 * `core/incident_vocabulary.py` is authoritative; this mirror saves a
 * round-trip
 */
export const INCIDENT_CLASS_NAMESPACE = [
  ...DORA_INCIDENT_CLASS_NAMESPACE,
  ...HIPAA_INCIDENT_CLASS_NAMESPACE,
] as const;
export type IncidentClass = (typeof INCIDENT_CLASS_NAMESPACE)[number];

/**
 * Sandbox state vocabulary per the High-Risk gate. The cloud enforces this
 * enum; the SDK refuses out-of-vocabulary values before the HTTP roundtrip
 */
export const SANDBOX_STATE_NAMESPACE = ["enabled", "disabled", "unavailable"] as const;
export type SandboxState = (typeof SANDBOX_STATE_NAMESPACE)[number];

/**
 * Producer-side `capture_topology` vocabulary mirroring the cloud SignRequest
 * Literal. ADVISORY: the server stamps the authoritative value from the ingress
 * route
 */
export const CAPTURE_TOPOLOGY_NAMESPACE = [
  "in_process_sdk",
  "network_proxy",
  "browser_extension",
  "mcp_proxy",
  "passive_telemetry",
  "github_sha_pull",
] as const;
export type CaptureTopology = (typeof CAPTURE_TOPOLOGY_NAMESPACE)[number];

/**
 * Durable-anchoring witnesses Asqav ships. The cloud `witness_policy` extension
 * accepts only this set; `rekor` is rejected as it is not a shipped witness
 */
export const WITNESS_NAMESPACE = ["rfc3161", "opentimestamps"] as const;
export type Witness = (typeof WITNESS_NAMESPACE)[number];

/**
 * Caller-declared N-of-M durable-anchoring quorum. `required` must be in `[1,
 * witnesses.length]` and `witnesses` a non-empty subset of the shipped two
 */
export interface WitnessPolicy {
  required: number;
  witnesses: Witness[];
}

/** Risk class controlled vocabulary. */
export type RiskClass = "low" | "medium" | "high" | "unknown";

/** Policy decision vocabulary; deny / rate_limit require `reason`. `none`
 * is the lifecycle opt-out gated to `protectmcp:lifecycle` receipts. */
export type PolicyDecision = "permit" | "deny" | "rate_limit" | "none";

/** Spec-shape decision vocabulary; `observation` is reserved to
 * lifecycle receipts emitted under `policyDecision="none"` (IETF -04). */
export type Decision = "allow" | "deny" | "rate_limit" | "observation";

/**
 * Map an original `policyDecision` token to the spec-shape `decision`. The
 * `none -> observation` row is gated to lifecycle receipts on the cloud side
 */
export const DECISION_MAP: Readonly<Record<string, Decision>> = Object.freeze({
  permit: "allow",
  allow: "allow",
  deny: "deny",
  rate_limit: "rate_limit",
  none: "observation",
});

/**
 * Translate `policyDecision` to the spec-shape `decision`. Falls back to
 * `"deny"` so a misconfigured caller never publishes an out-of-vocabulary token
 */
export function mapPolicyDecisionToDecision(
  policyDecision: string | null | undefined,
): Decision {
  return DECISION_MAP[(policyDecision ?? "").toLowerCase()] ?? "deny";
}

export { clearHooks, registerAfter, registerBefore } from "./hooks.js";
export type { AfterHook, BeforeHook } from "./hooks.js";
export {
  canonicalize,
  canonicalizeAction,
  canonicalizeToolArgs,
  hashAction,
} from "./canonicalize.js";
export { canonicalJson, safeStringify, toJsonSafeResult } from "./jcs.js";
export * as doors from "./doors.js";
export {
  verifyChain,
  deriveChainHash,
  FIRST_RECEIPT_SEED,
  type ChainRecord,
  type ChainStepResult,
  type ChainVerificationResult,
  type VerifyChainOptions,
} from "./replay.js";
export {
  SUPPORTED_ALGORITHMS,
  LOCAL_SIGNING_ALGORITHMS,
  isSupportedAlgorithm,
  isLocalSigningAlgorithm,
  generateKeypair,
  signMessage,
  verifyMessage,
  type SupportedAlgorithm,
  type LocalSigningAlgorithm,
  type LocalKeypair,
} from "./algorithms.js";
export { resolveMode, isAsqavCloudHost, type Mode } from "./mode.js";
export { BudgetTracker, type BudgetCheckResult, type BudgetTrackerOptions } from "./budget.js";
// Authoritative code-authorship path (POST /v1/code-authorship).
export {
  AUTHORITATIVE_CAPTURE_LAYER,
  CODE_AUTHORSHIP_ASSET_CLASS,
  CODE_AUTHORSHIP_PATH,
  CODE_AUTHORSHIP_PREDICATE_TYPE,
  CODE_AUTHORSHIP_WRITE_SCOPE,
  INTOTO_STATEMENT_TYPE,
  OBSERVATION_ONLY_CAPTURE_LAYERS,
  VERDICT_PASS,
  VERDICT_REJECT,
  computeAdvisoryDigest,
  parseCodeAuthorshipResponse,
  submitCodeAuthorship,
  subjectMatchesServer,
  verifyCodeAuthorshipEnvelope,
  type CodeAuthorshipOptions,
  type CodeAuthorshipResult,
  type CodeAuthorshipVerification,
} from "./codeAuthorship.js";
// Structured receipts: opt-in schema validation helpers
export {
  ValidationError,
  validateContextSchema,
  normalizeContext,
  type ContextSchema,
  type ContextSchemaField,
  type ContextSchemaFieldType,
} from "./schema.js";

// Detector plugins: pluggable DLP/policy gate
export {
  DetectorBlockedError,
  registerDetector,
  clearDetectors,
  runDetectors,
  type DetectorPlugin,
  type DetectorResult,
} from "./detectors.js";

// Compliance Receipts wire-shape projection helpers.
export {
  signatureEnvelopeFromResponse,
  anchorsFromResponse,
  encodeAnchorValue,
  type SignatureEnvelope,
  type AnchorEntry,
  type ProjectableResponse,
} from "./ietfProjection.js";

// Counterparty acknowledgment binding (IETF -04 counterparty_binding extension).
export {
  BINDING_SCOPE,
  PROFILE_VERSION,
  computeCounterpartyBinding,
  computeEnvelopeHash,
  termsDigestOf,
  verifyCounterpartyBinding,
  type CounterpartyBinding,
  type CounterpartyBindingVerification,
  type ComputeCounterpartyBindingOptions,
} from "./counterparty.js";
import { computeCounterpartyBinding, type CounterpartyBinding } from "./counterparty.js";

import {
  signatureEnvelopeFromResponse as _signatureEnvelopeFromResponse,
  anchorsFromResponse as _anchorsFromResponse,
  type SignatureEnvelope,
  type AnchorEntry,
} from "./ietfProjection.js";

/** Return the spec-shape envelope `{alg, kid, sig}` for a
 * SignatureResponse, or undefined for non-compliance receipts. */
export function signatureEnvelope(
  response: SignatureResponse | null | undefined,
): SignatureEnvelope | undefined {
  return _signatureEnvelopeFromResponse(response as never);
}

/** The receipt to hand a peer: `{signature_id, payload, signature}`.
 * Undefined outside compliance mode, which has no signed envelope. */
export function receiptOf(
  response: SignatureResponse | null | undefined,
): Record<string, unknown> | undefined {
  const signature = signatureEnvelope(response);
  if (!response || signature === undefined || !response.payload) return undefined;
  return { signature_id: response.signatureId, payload: response.payload, signature };
}

/** Return the cloud-supplied `anchors[]` array, or undefined for
 * non-compliance receipts. */
export function anchors(
  response: SignatureResponse | null | undefined,
): AnchorEntry[] | undefined {
  return _anchorsFromResponse(response as never);
}

/** Metadata keys allowed alongside a hash-only request. Mirrors the
 * Python whitelist; the server enforces its own. */
const HASH_ONLY_METADATA_WHITELIST = new Set<string>([
  "agent_id",
  "session_id",
  "action_type",
  "model_name",
  "tool_name",
  "parent_id",
]);

interface Config {
  readonly apiKey: string | null;
  readonly baseUrl: string;
  readonly mode: Mode;
  readonly orgSalt: Uint8Array | null;
}

let config: Config = Object.freeze({
  apiKey: null,
  // Same order as init(), so keyless verify() sees env and saved login
  baseUrl: resolveApiBase(),
  mode: "full-payload",
  orgSalt: null,
});
// Last base given to init(); a later init() without one keeps it
let explicitBase: string | null = null;

// === Errors ===

export class AsqavError extends Error {
  /** Docs page for the violated rule (rule 3.9). Set on wire-vocabulary
   * validation rejections so a developer does not have to grep the docs. */
  docsUrl?: string;
  constructor(message: string, docsUrl?: string) {
    super(message);
    this.name = "AsqavError";
    if (docsUrl !== undefined) this.docsUrl = docsUrl;
  }
}

export class AuthenticationError extends AsqavError {
  constructor(message = "Invalid API key") {
    super(message);
    this.name = "AuthenticationError";
  }
}

export class RateLimitError extends AsqavError {
  constructor(message = "Rate limit exceeded") {
    super(message);
    this.name = "RateLimitError";
  }
}

export class APIError extends AsqavError {
  statusCode: number;
  constructor(message: string, statusCode: number) {
    super(message);
    this.name = "APIError";
    this.statusCode = statusCode;
  }
}

/** Thrown when the API cannot be reached (refused, DNS, timeout, TLS).
 * An APIError with statusCode 0, so `instanceof APIError` still matches. */
export class AsqavConnectionError extends APIError {
  constructor(url: string, cause: unknown) {
    super(
      `Network error: ${causeText(cause)} (could not reach the Asqav API at ${url}; ` +
        "check ASQAV_API_URL or `asqav login --api-base`)",
      0,
    );
    this.name = "AsqavConnectionError";
  }
}

/** Text to sign holds a lone surrogate, so no receipt was made or sent. */
export class UnsignableTextError extends AsqavError {
  constructor(where: string) {
    super(
      `action not recorded: ${where} holds a lone surrogate (a character cut in half), ` +
        "which has no UTF-8 form; no receipt was made. Cut text between whole characters.",
    );
    this.name = "UnsignableTextError";
  }
}

/** Throw UnsignableTextError naming the first entry with a lone surrogate */
function refuseLoneSurrogate(values: Record<string, unknown>): void {
  for (const [where, value] of Object.entries(values)) {
    if (hasLoneSurrogate(value)) throw new UnsignableTextError(where);
  }
}

function oneLine(text: string, limit = 200): string {
  const flat = text.split(/\s+/).filter(Boolean).join(" ");
  const chars = Array.from(flat);
  return chars.length <= limit ? flat : `${chars.slice(0, limit - 3).join("")}...`;
}

function causeText(cause: unknown): string {
  const err = cause as { message?: unknown; cause?: { message?: unknown } } | null;
  const inner = err?.cause?.message;
  const text = typeof inner === "string" && inner ? `${err?.message}: ${inner}` : err?.message;
  return oneLine(typeof text === "string" ? text : String(cause));
}

/** Text of an error body member; an object may carry its own toString. */
function memberText(value: unknown): string {
  return value !== null && typeof value === "object" ? Object.prototype.toString.call(value) : String(value);
}

/** Field name of a validation entry; "?" when the location names none. */
function locationName(loc: unknown): string {
  return Array.isArray(loc) && loc.length > 0 ? memberText(loc[loc.length - 1]) : "?";
}

/** Server reason from a JSON error body: detail plus code. */
function reasonFromBody(body: unknown): string {
  if (body === null || typeof body !== "object" || Array.isArray(body)) return "";
  const rec = body as Record<string, unknown>;
  let detail = rec.detail || rec.error || rec.message;
  let code = rec.code;
  if (detail && typeof detail === "object" && !Array.isArray(detail)) {
    const inner = detail as Record<string, unknown>;
    code = code || inner.code;
    detail = inner.message || inner.detail;
  }
  if (Array.isArray(detail)) {
    detail = detail
      .filter((e): e is Record<string, unknown> => e !== null && typeof e === "object")
      .map((e) => `${locationName(e.loc)}: ${memberText(e.msg ?? "")}`)
      .join("; ");
  }
  let text = detail ? oneLine(memberText(detail)) : "";
  const codeText = code ? memberText(code) : "";
  if (codeText && !text.includes(codeText)) text = text ? `${text} (${codeText})` : codeText;
  return text;
}

/** One-line APIError message for an HTTP error status and its raw body text. */
export function _errorMessage(status: number, text: string): string {
  let body: unknown = null;
  try {
    body = JSON.parse(text);
  } catch {
    body = null;
  }
  const reason = reasonFromBody(body);
  if (reason) return reason;
  const flat = oneLine(text);
  if (!flat) return `HTTP ${status}`;
  if (!flat.includes("<")) return `HTTP ${status}: ${flat}`;
  return `HTTP ${status} with a non-JSON body (often a proxy or gateway error page)`;
}

/**
 * Thrown when a cloud response omits a field the SDK requires (rule 3.9), so a
 * caller gets a typed error naming the field instead of a silent `undefined`
 */
export class AsqavResponseError extends AsqavError {
  constructor(message: string, docsUrl?: string) {
    super(message, docsUrl);
    this.name = "AsqavResponseError";
  }
}

/** Docs page anchoring missing-required-field response errors (rule 3.9). */
export const RESPONSE_ERROR_DOCS_URL = SDK_CONSTANTS.RESPONSE_ERROR_DOCS_URL;

function wrongShape(message: string): AsqavResponseError {
  return new AsqavResponseError(message, RESPONSE_ERROR_DOCS_URL);
}

/** Return `value` if it is a JSON object, else throw a typed error. */
function requireObject<T extends object>(value: T): T {
  if (value === null || typeof value !== "object" || Array.isArray(value)) {
    throw wrongShape("response is not a JSON object");
  }
  return value;
}

/** Return `value` if it is a JSON array, else throw a typed error. */
function requireList<T>(value: T[]): T[] {
  if (!Array.isArray(value)) throw wrongShape("response is not a JSON array");
  return value;
}

/** Return the boolean `obj[key]`, never read from truthiness. */
function requireBoolean(obj: object, key: string): boolean {
  const value = requireField(obj, key);
  if (typeof value !== "boolean") throw wrongShape(`response field '${key}' is not a boolean`);
  return value;
}

/** Return the boolean `obj[key]`, or undefined if it is absent or null. */
function optionalBoolean(obj: object, key: string): boolean | undefined {
  const value = (requireObject(obj) as Record<string, unknown>)[key];
  return value === undefined || value === null ? undefined : requireBoolean(obj, key);
}

/** Parsed body of a success answer; throws a typed error if not JSON. */
async function responseJson<T>(response: Response): Promise<T> {
  try {
    return (await response.json()) as T;
  } catch {
    throw wrongShape("response is not valid JSON");
  }
}

/**
 * Return `obj[key]` or throw `AsqavResponseError` if the field is absent, so a
 * missing response field throws one typed error instead of reading `undefined`
 * at runtime
 */
function requireField<T = unknown>(obj: object, key: string): T {
  const rec = requireObject(obj) as Record<string, unknown>;
  if (!(key in rec) || rec[key] === undefined) {
    throw wrongShape(`response missing required field '${key}'`);
  }
  return rec[key] as T;
}

function sessionString(data: object, key: string): string {
  const value = requireField(data, key);
  if (typeof value !== "string") throw wrongShape(`response field '${key}' is not a string`);
  return value;
}

function sessionResponse(data: object, fallbackId?: string): SessionResponse {
  const row = requireObject(data) as Record<string, unknown>;
  const endedAt = row.ended_at;
  if (endedAt !== undefined && endedAt !== null && typeof endedAt !== "string") {
    throw wrongShape("response field 'ended_at' is not a string or null");
  }
  const sessionId = row.session_id === undefined && fallbackId !== undefined
    ? fallbackId : sessionString(row, "session_id");
  return {
    sessionId: fallbackId ?? sessionId,
    agentId: sessionString(row, "agent_id"),
    status: sessionString(row, "status"),
    startedAt: sessionString(row, "started_at"),
    endedAt,
  };
}

// === Public types ===

export interface InitOptions {
  apiKey?: string;
  baseUrl?: string;
  /**
   * Wire mode for ``Agent.sign``. Defaults to ``"auto"``: hash-only for
   * ``*.asqav.com``, full-payload otherwise. Reads ``ASQAV_MODE`` when
   * ``"auto"``
   */
  mode?: "auto" | "hash-only" | "full-payload";
  /** Optional 32-byte salt you generate and hold. CAVEAT: the
   * backend rejects caller-computed-HMAC hash-only bodies; send
   * `context` (`keyed_digest_requires_context`, `verified_keyed`)
   */
  orgSalt?: Uint8Array;
}

export interface AgentCreateOptions {
  name: string;
  /**
   * One of `ml-dsa-65` (default), `ml-dsa-44`, `ml-dsa-87`, `ed25519`, or
   * `es256`. Validated client-side; the cloud is the source of truth
   */
  algorithm?: SupportedAlgorithm | string;
  capabilities?: string[];
}

export interface UserIntent {
  signature: string;
  public_key: string;
  algorithm: 'ed25519' | 'ecdsa-p256' | 'webauthn' | string;
  key_id?: string;
  signed_message: string;
  signed_at: string;
}

export interface SignOptions {
  actionType: string;
  context?: Record<string, unknown>;
  /** Optional tool name when this action is a tool call. Surfaced in
   * the dashboard graph view. Only the name travels; tool args do not. */
  toolName?: string;
  /** Optional model name when this action is an LLM call (e.g. "gpt-4").
   * Only the name travels; the prompt does not. */
  modelName?: string;
  /** Optional parent action ID for linking child actions to their parent
   * in a workflow. Powers the agent graph view. */
  parentId?: string;
  /**
   * Optional agent_ids in the same org expected to countersign this record;
   * each peer calls ``agent.countersign(signatureId)``
   */
  coSigners?: string[];
  /**
   * Optional resolvable man_<token> mandate this sign is authorised under. The
   * cloud re-verifies it and builds the signed attestation; it is never a
   * request input
   */
  mandateId?: string;
  /** Optional user-intent envelope. The end user signs a digest of the
   * action and the SDK passes it through to the backend verbatim. */
  userIntent?: UserIntent;
  /**
   * Optional opaque per-call token. The cloud refuses one a live signature for
   * the same agent already holds, answering HTTP 409, so it does bound replay
   * inside that receipt's validity window. Set the window with `validSeconds`
   * or `expiresAt`
   */
  nonce?: string;
  /**
   * Optional validity window in seconds, setting `valid_until = signed_at +
   * validSeconds`. Mutually exclusive with `expiresAt`; passing both throws
   * `expiry_collision_guard`
   */
  validSeconds?: number;
  /** Counterparty pin: base64 executor pubkey expected on attestation;
   * other keys -> 403 `executor_key_mismatch`. */
  expectedExecutorPubkeyB64?: string;

  // === IETF Compliance Receipts profile fields ===

  /**
   * Emit the receipt under the IETF profile: fail-closed anchoring, a raised
   * retention floor, and the v3-20 envelope fields. Defaults to false
   */
  complianceMode?: boolean;

  /**
   * `sha256:<hex>` of the canonical Action object. Computed client-side when
   * omitted under `complianceMode=true`, over `{action_type, context}`
   */
  actionRef?: string;

  /** High-Risk gate. Caller-supplied; defaults to `"unavailable"` when
   * not provided and the receipt is High-Risk. */
  sandboxState?: SandboxState;

  /** Logical task iteration id, distinct from `session_id`. REQUIRED
   * for multi-step receipts. */
  iterationId?: string;

  /** Risk classification controlled vocabulary. */
  riskClass?: RiskClass;

  /** Incident class; canonical string or array of strings for
   * multi-regime cases. */
  incidentClass?: string | string[];

  /** Names a legal entity. Resolved server-side from
   * `Organization.legal_entity` when omitted. */
  issuerId?: string;

  /**
   * Digest of the request payload. Accepts `"sha256:<hex>"` or the wire object
   * form `{ hash, size?, preview? }`
   */
  payloadDigest?: string | { hash: string; size?: number; preview?: string };

  /**
   * Receipt namespace: `protectmcp:` decision | restraint | lifecycle |
   * acknowledgment | observation. Defaults to `protectmcp:decision`. Validated
   * client-side
   */
  receiptType?: ReceiptType;

  /**
   * Machine-readable code for `policy_decision in {deny, rate_limit}`, drawn
   * from the IETF rejection-reason vocabulary. The cloud is the source of truth
   */
  reason?: string;

  /**
   * Policy decision: `permit` (default), `deny`, `rate_limit`, or `none`.
   * `none` needs a `protectmcp:lifecycle` receiptType; `deny` / `rate_limit`
   * need `reason`
   */
  policyDecision?: PolicyDecision;

  /**
   * Producer-side topology, stamped on the audit-pack manifest and never on the
   * signed payload. Advisory; `passive_telemetry` requires
   * `protectmcp:observation`
   */
  captureTopology?: CaptureTopology;

  // === NSA CSI U/OO/6030316-26 alignment (cloud 0.5.0) ===

  /** `sha256:<hex>` of the tool output, forwarded verbatim. When omitted
   * and `result` is given, the digest is computed and sent by default */
  resultDigest?: string;

  /** Optional tool result; its digest is sent as `resultDigest` unless set */
  result?: Uint8Array | string | Record<string, unknown> | unknown[];

  /** Receipt validity horizon (ISO-8601 or POSIX), converted client-side to
   * `valid_seconds`. Mutually exclusive with `validSeconds`. */
  expiresAt?: string | number;

  /** Optional JSON schema describing the tool surface. With `toolName` and no
   * `toolFingerprint`, the SDK computes the fingerprint client-side via JCS. */
  toolSchema?: Record<string, unknown>;

  /**
   * Explicit fingerprint over the canonical `{tool_name, schema}` blob, 32 bare
   * lowercase hex chars (SHA-256[:32]). Use `computeToolFingerprint` to avoid
   * drift
   */
  toolFingerprint?: string;

  /**
   * `sha256:<hex>` of the agent's runtime configuration manifest, REQUIRED for
   * `protectmcp:lifecycle:configuration_change`. Use
   * `computeConfigManifestDigest`
   */
  configManifestDigest?: string;

  /** `sha256:<hex>` of the agent's CVE inventory snapshot at signing time. Use
   * `computeCveInventoryDigest` to avoid drift. */
  cveInventoryDigest?: string;

  /**
   * Build-provenance 4-tuple: `sha256:<hex>` of the executable that invoked the
   * action, binding build-side provenance into the signed receipt
   */
  executableHash?: string;

  /** Build-provenance 4-tuple. `sha256:<hex>` of the canonical CycloneDX
   * or SPDX SBOM document. MUST match `sha256:<64-hex>` (rule 11). */
  sbomDigest?: string;

  /** Build-provenance 4-tuple. https URL to the SLSA attestation envelope
   * for the executing build. */
  slsaProvenancePointer?: string;

  /** Build-provenance 4-tuple. https URL to the in-toto, Sigstore, or
   * Rekor entry covering the executing build. */
  supplyChainPointer?: string;

  /**
   * Caller-supplied MITRE ATT&CK technique ids. Self-declared, never
   * Asqav-verified; any populated taxonomy list sets
   * `framework_mappings_self_declared=true`
   */
  mitreTechniques?: string[];

  /** Caller-supplied list of MITRE ATLAS ids for AI-system threats
   * (e.g. `["AML.T0051", "AML.T0043"]`). Self-declared. */
  mitreAtlas?: string[];

  /** Caller-supplied list of OWASP Top 10 for LLM ids
   * (e.g. `["LLM01", "LLM02"]`). Self-declared. */
  owaspLlmTop10?: string[];

  /**
   * Caller-supplied OWASP Agentic Top 10 ids ASI01 through ASI10, without an
   * edition suffix. Self-declared
   */
  owaspAgenticTop10?: string[];

  /** Caller-supplied list of NIST AI RMF function ids and subcategories
   * (e.g. `["GOVERN-1.1", "MEASURE-2.7"]`). Self-declared. */
  nistAiRmf?: string[];

  /** Caller-supplied list of ISO/IEC 42001 control ids (e.g.
   * `["A.6.2.6"]`). Self-declared. */
  iso42001?: string[];

  /** Caller-supplied list of EU AI Act article ids (e.g.
   * `["Article-12", "Article-15", "Article-50"]`). Self-declared. */
  euAiActArticles?: string[];

  /**
   * Caller-supplied base64 RFC 3161 TimeStampResp (DER), preserved for offline
   * TSA chain verification independent of cloud-issued anchors
   */
  rfc3161Timestamp?: string;

  /**
   * Caller-declared N-of-M durable-anchoring quorum `{ required, witnesses }`.
   * Reaches `witness_quorum_met` only when `required` witnesses hold a real
   * inclusion proof
   */
  witnessPolicy?: WitnessPolicy;

  /**
   * Risk-acceptance receipt: identity that authored the acceptance, REQUIRED on
   * `protectmcp:lifecycle:risk_acceptance`. Bound into the signed bytes, never
   * authenticated
   */
  approverId?: string;

  /** Risk-acceptance receipt: identity that requested the acceptance.
   * Field only; never compared to `approverId`. */
  initiatorId?: string;

  /** Risk-acceptance receipt: free-text human rationale, REQUIRED on
   * `protectmcp:lifecycle:risk_acceptance`. Never parsed or scored. */
  acceptanceReason?: string;

  /** Risk-acceptance receipt: RFC 3339 wall-clock the approver authored the
   * acceptance. Producer-asserted; Asqav-attested time is the anchors. */
  acceptedAt?: string;

  /**
   * Risk-acceptance receipt: pointer to the prior acceptance this one replaces.
   * The chain stays immutable; supersession is a forward pointer only
   */
  supersedes?: string;

  /**
   * Risk-acceptance receipt: `sha256:<64 hex>` of the SARIF artifact the
   * acceptance rested on. Proves that SARIF existed unaltered; Asqav does not
   * re-run the scan
   */
  sarifDigest?: string;

  /** Risk-acceptance receipt: opaque pointer to a finding / rule id inside
   * the SARIF. Free-text; not resolved by Asqav. */
  findingRef?: string;

  /** Risk-acceptance receipt: opaque pointer to an approval ticket or HITL
   * approval id. Free-text correlation anchor. */
  approvalRef?: string;

  /**
   * Risk-acceptance receipt: producer-asserted risk snapshot, wired as
   * `risk_snapshot`. A numeric without `snapshotSource` is rejected so it is
   * never read as an Asqav score
   */
  riskSnapshot?: RiskSnapshot;

  /** Invocation pointer (`invocation_ref`), producer-asserted and unfenced:
   * names one invocation only, no uniqueness or exactly-once promise */
  invocationRef?: string;

  /**
   * Code-authorship receipt: opaque repository pointer, REQUIRED on
   * `protectmcp:lifecycle:code_authorship`. Recorded, never resolved by Asqav
   */
  repoRef?: string;

  /**
   * Code-authorship receipt: commit sha of the change, REQUIRED on
   * `protectmcp:lifecycle:code_authorship`. Recorded, never fetched or verified
   */
  commitSha?: string;

  /** Code-authorship receipt: base sha the change is measured against.
   * Producer-asserted; recorded, not verified. */
  baseSha?: string;

  /** Code-authorship receipt: `sha256:<64 hex>` of the change / diff artifact.
   * Proves THAT diff existed unaltered; Asqav does not re-run or diff it. */
  changeDigest?: string;

  /** Code-authorship receipt: opaque pointer to the change (PR / patch id).
   * Free-text; not resolved by Asqav. */
  changeRef?: string;

  /** Code-authorship receipt: opaque pointer to a change-approval ticket or
   * HITL approval id. Free-text correlation anchor. */
  changeApprovalRef?: string;

  /** Code-authorship receipt: closed vocabulary class of the change,
   * one of read|write|delete|execute|deploy. */
  changeClass?: string;

  /**
   * Code-authorship receipt: producer-asserted author, wired as `authored_by`.
   * A populated `modelId` / `modelVersion` requires `attestationSource`
   */
  authoredBy?: AuthoredBy;

  /** Binds this receipt to the peer receipt it acknowledges; only on
   * receiptType=protectmcp:acknowledgment under compliance mode. */
  counterpartyBinding?: CounterpartyBinding;

  /**
   * Optional schema for context. Validates and normalises context before
   * signing; throws ValidationError on mismatch
   */
  contextSchema?: ContextSchema | ((ctx: Record<string, unknown>) => void);
}

/**
 * Producer-asserted point-in-time snapshot of third-party risk signals,
 * mirroring the cloud RiskSnapshot. A numeric without `snapshotSource` is
 * rejected; numerics are strings on the wire
 */
export interface RiskSnapshot {
  /** RFC 3339 read-time of the signals (REQUIRED). Producer-asserted. */
  snapshotAt: string;
  /** Free-text source label. REQUIRED when any numeric is present. */
  snapshotSource: string;
  /** EPSS probability as a STRING (floats rejected). Producer-asserted. */
  epss?: string;
  /** CVSS base score as a STRING. Producer-asserted; not computed by Asqav. */
  cvss?: string;
  /** CVSS vector string snapshot. Producer-asserted; not parsed by Asqav. */
  cvssVector?: string;
  /**
   * Whether the CVE was in the named KEV catalog at snapshotAt, as observed
   */
  kevListed?: boolean;
  /**
   * CVE ids the snapshot pertains to; non-empty array, entries <= 128 chars
   */
  cveIds?: string[];
}

/**
 * Producer-asserted author of a code change, mirroring the cloud AuthoredBy. A
 * populated `modelId` / `modelVersion` requires `attestationSource`; wired as
 * snake_case
 */
export interface AuthoredBy {
  /** Human author identity (free-text id / email). Producer-asserted. */
  humanId?: string;
  /** Model id if a model authored the change. Requires attestationSource. */
  modelId?: string;
  /**
   * Model version if a model authored the change. Requires attestationSource
   */
  modelVersion?: string;
  /** Free-text label naming where the machine-authorship claim came from.
   * REQUIRED when modelId / modelVersion is present. */
  attestationSource?: string;
}

export interface CoSignature {
  agentId: string;
  signature: string;
  signedAt: string;
}

export interface SignatureResponse {
  /**
   * Polymorphic: base64 string in non-compliance mode, `{alg, kid, sig}` under
   * compliance mode. Use `signatureEnvelope()` for the dict form
   */
  signature: string | SignatureEnvelope;
  signatureId: string;
  actionId: string;
  timestamp: string;
  verificationUrl: string;
  algorithm?: string;
  chainHash?: string;
  /** Agents the original signer expects to countersign this record. */
  requiredCoSigners?: string[];
  /** Signatures appended by countersigning peers, in arrival order. */
  coSignatures?: CoSignature[];
  /** URL pattern (relative) for peers to POST their countersignature to. */
  countersignUrl?: string;
  /** True when the server validated a user_intent envelope on this record. */
  userIntentVerified?: boolean;
  /** True when the cloud emitted this receipt under the IETF profile. */
  complianceMode?: boolean;
  /** IETF chain link: `sha256(canonicalJson(predecessor_envelope))`,
   * lowercase 64-hex. First record per agent is `"0".repeat(64)`. */
  previousReceiptHash?: string;
  /** `sha256:<hex>` of the canonical Action object. */
  actionRef?: string;
  /** `sha256:<hex>` of the policy artefact retained for this receipt. */
  policyDigest?: string;
  /** Receipt namespace echoed from the request. */
  receiptType?: string;
  /** Resolved legal entity for this receipt. */
  issuerId?: string;
  /**
   * Original `policy_decision` echoed from the request, kept for backward
   * compat with tooling built against the pre-spec implementation
   */
  policyDecision?: PolicyDecision;
  /** Spec-shape `decision`: echoed from cloud or mapped from
   * `policyDecision` for older servers. Undefined for non-compliance. */
  decision?: Decision;
  /** Compliance Receipts envelope: the canonical signed dict. None on
   * non-compliance receipts. */
  payload?: Record<string, unknown>;
  /**
   * Compliance Receipts envelope: the type-discriminated anchors array. None on
   * non-compliance receipts; `[]` before anchors land
   */
  anchors?: AnchorEntry[];
}

export interface SessionResponse {
  sessionId: string;
  agentId: string;
  status: string;
  startedAt: string;
  endedAt?: string | null;
}

/** Detailed sub-checks beside `verified`; `validationLabel` is the main
 * failure reason. IETF sub-axes fill only on compliance-mode receipts */
export interface VerificationDetail {
  signerKeyMatch: boolean;
  signatureValid: boolean;
  algorithmMatch: boolean;
  agentActive: boolean;
  validationLabel:
    | "valid"
    | "invalid_signature"
    | "signature_expired"
    | "signer_key_changed"
    | "algorithm_mismatch"
    | "agent_inactive"
    | "agent_unknown"
    | "agent_revoked_before_issuance"
    | "chain_break"
    | "anchor_invalid"
    | "missing_required_field"
    | "signed_at_skew"
    | string;
  /** Skew vs verifier wall clock; beyond the cloud's bound -> reject. */
  signedAtSkewSeconds?: number;
  /**
   * True when the cloud could rederive the chain hash from the stored
   * `signed_envelope` and the predecessor matches. Undefined on
   * non-compliance-mode records
   */
  chainValid?: boolean;
  /** OTS proof bool form. True when the OpenTimestamps proof rederived. */
  anchorValidOts?: boolean;
  /** Timestamp anchor bool form. True when the timestamp rederived. */
  anchorValidRfc3161?: boolean;
  /**
   * Tri-state OTS status: `pending` inside the upgrade window, `invalid` on
   * corruption or staleness, `valid` for the Bitcoin block-confirmed case
   */
  anchorStatusOts?: "valid" | "pending" | "invalid";
  /** Timestamp anchor outcome. Deterministic at issuance; never
   * `pending`. */
  anchorStatusRfc3161?: "valid" | "pending" | "invalid";
  /**
   * REQUIRED-fields presence check, surfacing column names NULLed
   * post-issuance. Empty or undefined means every required field is present
   */
  missingFields?: string[];
  /** True when the policy digest at issuance resolved to a known artefact. */
  policyDigestResolved?: boolean;
  /**
   * Set when more than one receipt exists for the (action_ref, issuer_id) pair.
   * A reporting flag, not a verification downgrade
   */
  duplicateEmissionCandidate?: boolean | string;
  /**
   * Regulator tokens the cloud derived for the receipt (e.g. `eu_ai_act`,
   * `dora`). Empty or undefined on non-compliance-mode receipts
   */
  regimesSatisfied?: string[];
}

/**
 * Execution-evidence projection on a verification response. `label` is one of
 * result_bound | digest_present | none_by_design | absent; `resultDigest`
 * echoes the bound hash
 */
export interface ExecutionEvidence {
  present: boolean;
  label: "result_bound" | "digest_present" | "none_by_design" | "absent" | string;
  resultDigest?: string | null;
  resultBound?: boolean;
  noneByDesign?: boolean;
}

/**
 * Anchor attestation state: `status` is none | pending | confirmed | failed.
 * Field names are provider-agnostic so the shape survives a switch off
 * OpenTimestamps + Bitcoin
 */
export interface BitcoinAnchorStatus {
  status: "none" | "pending" | "confirmed" | "failed" | string;
  anchorTxRef?: string | null;
  anchorBlockHeight?: number | null;
}

export interface VerificationResponse {
  signatureId: string;
  agentId: string;
  agentName?: string;
  actionId?: string;
  actionType?: string;
  payload?: unknown;
  signature?: string;
  algorithm: string;
  signedAt: string;
  verified: boolean;
  verificationUrl?: string;
  verificationDetail?: VerificationDetail;
  /** Execution-evidence projection: whether the receipt captured
   * execution output, or none by design on a decision receipt. */
  executionEvidence?: ExecutionEvidence;
  /** Receipt kind. Always `"signature"` for this response shape. */
  type?: string;
  /** Bitcoin anchor state; `status: "none"` when the receipt has no anchor. */
  bitcoinAnchor?: BitcoinAnchorStatus;
  /** IETF projection of the signed envelope: `{alg, kid}`. Undefined on
   * non-compliance-mode receipts. */
  signatureEnvelope?: { alg: string; kid: string } & Record<string, string>;
  /**
   * IETF anchors projection: `{type, value, ...}` per anchor, `type` being
   * `"opentimestamps"` or `"rfc3161"`. Undefined on non-compliance-mode
   * receipts
   */
  anchors?: Array<
    {
      type: "opentimestamps" | "rfc3161" | string;
      value: string;
    } & Record<string, unknown>
  >;
  /** Algorithm registry version in force at issuance. Undefined on
   * rows lacking the column. */
  algorithmRegistryVersion?: string;
}

export interface AppliedAttestationOptions {
  signatureId: string;
  appliedAt: string;
  outcome: "success" | "fail" | "partial";
  errorCode?: string | null;
  executorPubkeyB64: string;
  executorAlgorithm: string;
  signatureB64: string;
}

export interface AppliedAttestationResponse {
  signatureId: string;
  appliedAttestation: {
    appliedAt: string;
    outcome: string;
    errorCode: string | null;
    executorPubkeyB64: string;
    executorAlgorithm: string;
    signatureB64: string;
  };
}

export interface ListRejectedAttemptsOptions {
  failureReason?: string;
  agentId?: string;
  hours?: number;
  limit?: number;
  offset?: number;
}

export interface RejectedAttempt {
  id: number;
  createdAt: string;
  organizationId: string | null;
  agentId: string | null;
  endpoint: string;
  actionType: string | null;
  failureReason: string;
  statusCode: number;
  suppliedSignerKey: string | null;
  suppliedSignaturePrefix: string | null;
  ip: string | null;
  userAgent: string | null;
  requestId: string | null;
  detail: string | null;
}

export interface RejectedAttemptList {
  items: RejectedAttempt[];
  total: number;
  limit: number;
  offset: number;
}

export interface ListSessionsOptions {
  agentId?: string;
  status?: string;
  limit?: number;
}

export interface ExportAuditOptions {
  startDate?: string;
  endDate?: string;
  agentId?: string;
}

export interface PreflightResult {
  cleared: boolean;
  agentActive: boolean;
  policyAllowed: boolean;
  reasons: string[];
  explanation: string;
  checksComplete: boolean;
}

// === init ===

export function init(options: InitOptions = {}): void {
  config = resolveConnection(options, explicitBase ?? resolveApiBase());
  explicitBase = options.baseUrl ?? explicitBase;
}

function resolveConnection(options: InitOptions, fallbackBase: string): Config {
  const apiKey = resolveApiKey(options.apiKey);
  if (!apiKey) {
    throw new AuthenticationError(
      "API key required. Run `asqav login`, set ASQAV_API_KEY, or pass apiKey " +
        "to init(). A saved key is read from ~/.asqav/credentials. Get yours at asqav.com",
    );
  }
  const baseUrl = options.baseUrl ?? fallbackBase;
  if (!isAllowedServiceUrl(baseUrl)) {
    throw new AsqavError(
      `API base URL must use https:// (http:// is allowed only for loopback hosts): ${baseUrl}`,
    );
  }
  const mode = resolveMode(
    baseUrl,
    process.env.ASQAV_MODE ?? null,
    options.mode ?? "auto",
  );
  const orgSalt = options.orgSalt == null ? null : new Uint8Array(options.orgSalt);
  return Object.freeze({ apiKey, baseUrl, mode, orgSalt });
}

function ensureInitialized(connection: Config): void {
  if (!connection.apiKey) {
    throw new AuthenticationError("Call init() first. Get your API key at asqav.com");
  }
}

/** Options for the one-call govern() entrypoint. */
export interface GovernOptions {
  /** Asqav API key. Defaults to ASQAV_API_KEY env var. */
  apiKey?: string;
  /** Human-readable name for the new agent (default: "default-agent"). */
  agentName?: string;
  /**
   * If supplied, retrieves the existing agent instead of creating a new one
   */
  agentId?: string;
  /** Signing algorithm (default: "ml-dsa-65"). */
  algorithm?: string;
  /** Capability strings for the new agent. */
  capabilities?: string[];
  /** Override API base URL (for testing). */
  baseUrl?: string;
  /** Wire mode - "auto" (default), "hash-only", or "full-payload". */
  mode?: "auto" | "hash-only" | "full-payload";
  /**
   * Optional 32-byte HMAC salt for hash-only mode, generated and held by
   * you. Unset means an unsalted SHA-256 digest. See InitOptions.orgSalt.
   */
  orgSalt?: Uint8Array;
}

/**
 * One-call governance entrypoint: init + Agent.create (or Agent.get). Pass
 * apiKey (or ASQAV_API_KEY) and agentName; supply agentId to fetch existing
 */
export async function govern(options: GovernOptions = {}): Promise<Agent> {
  init({
    apiKey: options.apiKey,
    baseUrl: options.baseUrl,
    mode: options.mode,
    orgSalt: options.orgSalt,
  });
  if (options.agentId !== undefined) {
    return Agent.get(options.agentId);
  }
  return Agent.create({
    name: options.agentName ?? "default-agent",
    algorithm: options.algorithm,
    capabilities: options.capabilities,
  });
}

// === HTTP request helper with retry ===

const RETRY_STATUSES = new Set([429, 500, 502, 503, 504]);
const MAX_ATTEMPTS = 3;

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export async function request<T = unknown>(
  method: string,
  path: string,
  body?: unknown,
): Promise<T> {
  return requestWithConnection<T>(config, method, path, body);
}

async function requestWithConnection<T>(
  connection: Config,
  method: string,
  path: string,
  body?: unknown,
  emptyResponse?: T,
): Promise<T> {
  ensureInitialized(connection);
  if (!isAllowedServiceUrl(connection.baseUrl)) {
    throw new AsqavError(
      `API base URL must use https:// (http:// is allowed only for loopback hosts): ${connection.baseUrl}`,
    );
  }

  const url = connection.baseUrl.replace(/\/+$/, "") + (path.startsWith("/") ? path : `/${path}`);
  const headers: Record<string, string> = {
    "X-API-Key": connection.apiKey as string,
    "Content-Type": "application/json",
    Accept: "application/json",
    ...userAgentHeaders(),
  };

  let lastError: Error | null = null;
  for (let attempt = 1; attempt <= MAX_ATTEMPTS; attempt++) {
    let response: Response;
    try {
      response = await fetch(url, {
        method,
        headers,
        body: body !== undefined ? JSON.stringify(body) : undefined,
        redirect: "error",
      });
    } catch (err) {
      lastError = err instanceof Error ? err : new Error(String(err));
      if (attempt < MAX_ATTEMPTS) {
        await sleep(2 ** (attempt - 1) * 250);
        continue;
      }
      throw new AsqavConnectionError(url, lastError);
    }
    if (!isSameOrigin(url, response.url)) {
      throw new AsqavError(`Refusing response redirected away from ${url}`);
    }
    if (response.status >= 300 && response.status < 400) {
      throw new AsqavError(`Refusing redirect from ${url} (HTTP ${response.status})`);
    }

    if (response.status === 401) {
      throw new AuthenticationError("Invalid API key");
    }
    if (response.status === 429) {
      if (attempt < MAX_ATTEMPTS) {
        await sleep(2 ** (attempt - 1) * 500);
        continue;
      }
      throw new RateLimitError("Rate limit exceeded. Upgrade at asqav.com/pricing");
    }
    if (RETRY_STATUSES.has(response.status) && attempt < MAX_ATTEMPTS) {
      await sleep(2 ** (attempt - 1) * 500);
      continue;
    }
    if (response.status >= 400) {
      const text = await response.text().catch(() => "");
      throw new APIError(_errorMessage(response.status, text || response.statusText), response.status);
    }

    if (response.status === 204) {
      return emptyResponse as T;
    }

    return responseJson<T>(response);
  }

  throw new APIError(`Request failed after ${MAX_ATTEMPTS} attempts`, 0);
}

// === Sign body builder (mode-aware) ===

/**
 * Merge explicit kwargs into the caller's context as underscored sentinel keys
 * so the hash-only metadata builder picks them up. Returns the original ref
 * when none were present
 */
function surfaceKwargsIntoContext(options: SignOptions): Record<string, unknown> {
  const initial = options.context ?? {};
  if (
    options.toolName === undefined
    && options.modelName === undefined
    && options.parentId === undefined
  ) {
    return initial;
  }
  const merged: Record<string, unknown> = { ...initial };
  if (options.toolName !== undefined) merged._tool_name = options.toolName;
  if (options.modelName !== undefined) merged._model_name = options.modelName;
  if (options.parentId !== undefined) merged._parent_id = options.parentId;
  return merged;
}

/**
 * Fail-fast vocabulary checks pre-roundtrip; cloud stays source of truth,
 * throws first offense
 */
const OWASP_AGENTIC_TOP10_IDS = new Set([
  "ASI01", "ASI02", "ASI03", "ASI04", "ASI05", "ASI06", "ASI07", "ASI08", "ASI09", "ASI10",
]);

function validateSignExtensions(options: SignOptions): void {
  // Rule 11 lockstep: per-field tokens mirror cloud
  // <field>_not_sha256_wire_form
  const _digestChecks: Array<[string, string | undefined]> = [
    ["config_manifest_digest", options.configManifestDigest],
    ["cve_inventory_digest", options.cveInventoryDigest],
    ["executable_hash", options.executableHash],
    ["sbom_digest", options.sbomDigest],
  ];
  for (const [name, value] of _digestChecks) {
    if (value !== undefined && !SHA256_HEX_RE.test(value)) {
      throw new AsqavError(
        `${name}_not_sha256_wire_form: must look like 'sha256:<64 lowercase hex>'.`,
      );
    }
  }
  if (options.toolFingerprint !== undefined && !TOOL_FINGERPRINT_RE.test(options.toolFingerprint)) {
    throw new AsqavError(
      "tool_fingerprint_not_32_hex_chars: must be 32 lowercase hex chars (SHA-256[:32]).",
    );
  }
  const _pointerChecks: Array<[string, string | undefined]> = [
    ["slsa_provenance_pointer", options.slsaProvenancePointer],
    ["supply_chain_pointer", options.supplyChainPointer],
  ];
  for (const [name, value] of _pointerChecks) {
    if (value !== undefined && !(value.startsWith("https://") || value.startsWith("http://"))) {
      throw new AsqavError(
        `pointer_url_guard: ${name} must be an http(s) URL`,
      );
    }
  }
  // Threat-framework taxonomy validators; verbatim guard tokens kept in
  // lockstep with the cloud SignRequest validator
  const _taxonomyChecks: Array<[string, string[] | undefined]> = [
    ["mitre_techniques", options.mitreTechniques],
    ["mitre_atlas", options.mitreAtlas],
    ["owasp_llm_top10", options.owaspLlmTop10],
    ["owasp_agentic_top10", options.owaspAgenticTop10],
    ["nist_ai_rmf", options.nistAiRmf],
    ["iso_42001", options.iso42001],
    ["eu_ai_act_articles", options.euAiActArticles],
  ];
  for (const [name, value] of _taxonomyChecks) {
    if (value === undefined) continue;
    if (!Array.isArray(value) || value.length === 0) {
      throw new AsqavError(
        `${name}_must_be_non_empty_list: pass a non-empty list of strings or omit the field.`,
      );
    }
    for (const item of value) {
      if (typeof item !== "string" || item.length === 0 || item.length > 128) {
        throw new AsqavError(
          `${name}_entry_invalid: each entry must be a non-empty string of length <= 128.`,
        );
      }
      if (name === "owasp_agentic_top10" && !OWASP_AGENTIC_TOP10_IDS.has(item)) {
        throw new AsqavError(
          `${name}_entry_invalid: use bare ASI01 through ASI10 without an edition suffix.`,
        );
      }
    }
  }
  if (options.rfc3161Timestamp !== undefined) {
    const t = options.rfc3161Timestamp;
    if (typeof t !== "string" || t.length === 0) {
      throw new AsqavError(
        "rfc3161_timestamp_not_base64: must be a non-empty base64-encoded TimeStampResp.",
      );
    }
    // Tight base64 shape check; reject any non-base64 char or bad padding.
    if (!/^[A-Za-z0-9+/]+={0,2}$/.test(t) || (t.length % 4) !== 0) {
      throw new AsqavError(
        "rfc3161_timestamp_not_base64: must be valid base64.",
      );
    }
    try {
      // Buffer is a Node global; no require() needed - avoids CJS shim in .mjs
      // bundle
      const decoded = Buffer.from(t, "base64");
      const reencoded = decoded.toString("base64");
      // Reject when re-encoded form differs (catches non-canonical padding).
      if (reencoded !== t) {
        throw new AsqavError(
          "rfc3161_timestamp_not_base64: must be valid base64.",
        );
      }
    } catch (err) {
      if (err instanceof AsqavError) throw err;
      throw new AsqavError(
        `rfc3161_timestamp_not_base64: must be valid base64 (decode failed: ${err}).`,
      );
    }
  }
}

function validateSignOptions(options: SignOptions, complianceMode: boolean): void {
  if (
    options.receiptType !== undefined
    && !(RECEIPT_TYPE_NAMESPACE as readonly string[]).includes(options.receiptType)
  ) {
    throw new AsqavError(
      `invalid_receipt_type: must be one of ${RECEIPT_TYPE_NAMESPACE.join(", ")}`,
    );
  }
  if (
    (options.policyDecision === "deny" || options.policyDecision === "rate_limit")
    && !options.reason
  ) {
    throw new AsqavError(
      "missing_reason: policy_decision=deny|rate_limit requires a `reason` code",
    );
  }
  if (
    options.sandboxState !== undefined
    && !(SANDBOX_STATE_NAMESPACE as readonly string[]).includes(options.sandboxState)
  ) {
    throw new AsqavError(
      `invalid_sandbox_state: '${options.sandboxState}' must be one of ${SANDBOX_STATE_NAMESPACE.join(", ")}`,
    );
  }
  if (
    options.captureTopology !== undefined
    && !(CAPTURE_TOPOLOGY_NAMESPACE as readonly string[]).includes(options.captureTopology)
  ) {
    throw new AsqavError(
      `invalid_capture_topology: '${options.captureTopology}' must be one of ${CAPTURE_TOPOLOGY_NAMESPACE.join(", ")}`,
    );
  }
  // Rule 8 lockstep with the cloud SignRequest validator: passive_telemetry
  // pairs only with protectmcp:observation or its result_bound form
  if (
    options.captureTopology === "passive_telemetry"
    && options.receiptType !== undefined
    && options.receiptType !== "protectmcp:observation"
    && options.receiptType !== "protectmcp:observation:result_bound"
  ) {
    const offending = options.receiptType.split(":").slice(1).join(":") || options.receiptType;
    throw new AsqavError(
      `false_attestation_guard: capture_topology=passive_telemetry receipts must use receipt_type=protectmcp:observation[:result_bound], not :${offending} (rule 8)`,
    );
  }
  // Rule 9 lockstep with the cloud SignRequest cross-field validator
  if (
    options.receiptType === "protectmcp:lifecycle:configuration_change"
    && options.configManifestDigest === undefined
  ) {
    throw new AsqavError(
      "configuration_change_missing_config_manifest_digest: receipt_type=protectmcp:lifecycle:configuration_change requires config_manifest_digest (sha256:<64 hex>).",
    );
  }
  if (
    options.receiptType === "protectmcp:observation:result_bound"
    && options.resultDigest === undefined
  ) {
    throw new AsqavError(
      "result_bound_missing_result_digest: receipt_type=protectmcp:observation:result_bound requires result_digest (sha256:<64 hex>).",
    );
  }
  // Rule 10: an absolute horizon plus a duration is ambiguous; reject both
  if (options.validSeconds !== undefined && options.expiresAt !== undefined) {
    throw new AsqavError(
      "expiry_collision_guard: pass either valid_seconds or expires_at, not both (rule 10)",
    );
  }
  validateSignExtensions(options);
  validateWitnessPolicy(options.witnessPolicy);
  validateIncidentClass(options.incidentClass);
  // Risk-acceptance receipt: shape + namespace fence + no-policy opt-out +
  // compliance_mode requirement, lockstep with the cloud SignRequest validator.
  validateRiskAcceptance(options, complianceMode);
  // Code-authorship receipt: shape + namespace fence + no-policy opt-out +
  // compliance_mode requirement, lockstep with the cloud SignRequest validator.
  validateCodeAuthorship(options, complianceMode);
  // Binding fenced to the acknowledgment receipt, as in the cloud's
  // admit_counterparty_binding
  validateCounterpartyBinding(options, complianceMode);
}

function validateCounterpartyBinding(options: SignOptions, complianceMode: boolean): void {
  const binding = options.counterpartyBinding;
  if (binding === undefined) return;
  if (options.receiptType !== ACKNOWLEDGMENT_RECEIPT_TYPE || !complianceMode) {
    throw new AsqavError(
      `counterparty_binding_requires_acknowledgment_receipt: counterparty_binding is only valid on receipt_type=${ACKNOWLEDGMENT_RECEIPT_TYPE} with compliance_mode=true.`,
    );
  }
  for (const key of ["envelope_hash", "receipt_ref"] as const) {
    if (typeof binding[key] !== "string" || !binding[key]) {
      throw new AsqavError(`counterparty_binding_malformed: ${key} must be a non-empty string.`);
    }
  }
}

/**
 * Reject malformed `witnessPolicy` before the HTTP roundtrip, in lockstep with
 * the cloud extension. Guard tokens match the Python SDK so errors round-trip
 * through the vectors
 */
function validateWitnessPolicy(value: WitnessPolicy | undefined): void {
  if (value === undefined) return;
  if (typeof value !== "object" || value === null || Array.isArray(value)) {
    throw new AsqavError(
      'witness_policy_invalid: must be an object { required: number, witnesses: [...] }.',
    );
  }
  const { required, witnesses } = value;
  if (!Array.isArray(witnesses) || witnesses.length === 0) {
    throw new AsqavError(
      `witness_policy_witnesses_must_be_non_empty_list: witnesses must be a non-empty list drawn from ${WITNESS_NAMESPACE.join(", ")}.`,
    );
  }
  for (const w of witnesses) {
    if (!(WITNESS_NAMESPACE as readonly string[]).includes(w)) {
      throw new AsqavError(
        `witness_policy_unknown_witness: '${w}' is not a shipped witness; witnesses must be a subset of ${WITNESS_NAMESPACE.join(", ")} (rekor is rejected).`,
      );
    }
  }
  if (new Set(witnesses).size !== witnesses.length) {
    throw new AsqavError(
      "witness_policy_duplicate_witness: witnesses must not contain duplicates.",
    );
  }
  if (typeof required !== "number" || !Number.isInteger(required)) {
    throw new AsqavError(
      "witness_policy_required_must_be_int: required must be an integer in [1, witnesses.length].",
    );
  }
  if (required < 1 || required > witnesses.length) {
    throw new AsqavError(
      `witness_policy_required_out_of_range: required must be in [1, ${witnesses.length}] (got ${required}).`,
    );
  }
}

/**
 * Reject `incident_class` values outside the canonical union. Accepts a single
 * value, an array, or undefined / empty string (skip)
 */
function validateIncidentClass(value: string | string[] | undefined): void {
  if (value === undefined || value === "") return;
  const values = Array.isArray(value) ? value : [value];
  for (const ic of values) {
    if (!(INCIDENT_CLASS_NAMESPACE as readonly string[]).includes(ic)) {
      throw new AsqavError(
        `invalid_incident_class: '${ic}' must be one of ${INCIDENT_CLASS_NAMESPACE.join(", ")}`,
      );
    }
  }
}

/** Receipt type carrying the risk-acceptance extension fields. */
const RISK_ACCEPTANCE_RECEIPT_TYPE = "protectmcp:lifecycle:risk_acceptance";

/**
 * Reject a malformed `riskSnapshot` before the HTTP roundtrip, in lockstep with
 * the cloud validator. Verbatim guard tokens match the Python SDK
 */
function validateRiskSnapshot(rs: RiskSnapshot | undefined): void {
  if (rs === undefined) return;
  if (typeof rs !== "object" || rs === null || Array.isArray(rs)) {
    throw new AsqavError(
      `risk_snapshot_not_object: risk_snapshot must be an object of producer-asserted snapshot signals (got: ${JSON.stringify(rs).slice(0, 64)})`,
      RISK_ACCEPTANCE_DOCS_URL,
    );
  }
  if (typeof rs.snapshotAt !== "string" || rs.snapshotAt.length === 0) {
    throw new AsqavError(
      "risk_snapshot_missing_snapshot_at: snapshotAt (RFC 3339 string) is required on a risk_snapshot.",
      RISK_ACCEPTANCE_DOCS_URL,
    );
  }
  const numericPresent = rs.epss !== undefined
    || rs.cvss !== undefined
    || rs.cvssVector !== undefined
    || rs.kevListed !== undefined;
  if (numericPresent && (typeof rs.snapshotSource !== "string" || rs.snapshotSource.length === 0)) {
    throw new AsqavError(
      "risk_snapshot_numeric_requires_snapshot_source: a populated risk_snapshot signal requires snapshot_source so the value is never read as an Asqav-derived score.",
      RISK_ACCEPTANCE_DOCS_URL,
    );
  }
  for (const [name, value] of [["epss", rs.epss], ["cvss", rs.cvss]] as const) {
    if (value !== undefined && typeof value !== "string") {
      throw new AsqavError(
        `risk_snapshot_${name}_not_string: numeric risk signals MUST be strings on the wire, never floats.`,
        RISK_ACCEPTANCE_DOCS_URL,
      );
    }
  }
  if (rs.cveIds !== undefined) {
    if (!Array.isArray(rs.cveIds) || rs.cveIds.length === 0) {
      throw new AsqavError(
        "risk_snapshot_cve_ids_must_be_non_empty_list: pass a non-empty list of strings or omit cveIds.",
        RISK_ACCEPTANCE_DOCS_URL,
      );
    }
    for (const entry of rs.cveIds) {
      if (typeof entry !== "string" || entry.length === 0 || entry.length > 128) {
        throw new AsqavError(
          "risk_snapshot_cve_ids_entry_invalid: each cve id must be a non-empty string of length <= 128.",
          RISK_ACCEPTANCE_DOCS_URL,
        );
      }
    }
  }
}

/**
 * Reject malformed risk-acceptance receipts before the HTTP roundtrip, in
 * lockstep with the cloud validator. `complianceMode` is required so the fields
 * reach the signed bytes
 */
function validateRiskAcceptance(options: SignOptions, complianceMode: boolean): void {
  if (options.sarifDigest !== undefined && !SHA256_HEX_RE.test(options.sarifDigest)) {
    throw new AsqavError(
      `sarif_digest_not_sha256_wire_form: must look like 'sha256:<64 lowercase hex>' (got: ${options.sarifDigest.slice(0, 64)}).`,
      RISK_ACCEPTANCE_DOCS_URL,
    );
  }
  validateRiskSnapshot(options.riskSnapshot);
  const riskFieldsPresent = options.approverId !== undefined
    || options.initiatorId !== undefined
    || options.acceptanceReason !== undefined
    || options.acceptedAt !== undefined
    || options.supersedes !== undefined
    || options.sarifDigest !== undefined
    || options.findingRef !== undefined
    || options.approvalRef !== undefined
    || options.riskSnapshot !== undefined;
  if (riskFieldsPresent && options.receiptType !== RISK_ACCEPTANCE_RECEIPT_TYPE) {
    throw new AsqavError(
      `risk_acceptance_fields_require_risk_acceptance_receipt: approver_id / initiator_id / acceptance_reason / accepted_at / supersedes / sarif_digest / finding_ref / approval_ref / risk_snapshot are only valid on receipt_type=${RISK_ACCEPTANCE_RECEIPT_TYPE}.`,
      RISK_ACCEPTANCE_DOCS_URL,
    );
  }
  if (options.receiptType === RISK_ACCEPTANCE_RECEIPT_TYPE) {
    if (!options.approverId || !options.acceptanceReason) {
      throw new AsqavError(
        `risk_acceptance_missing_required_field: receipt_type=${RISK_ACCEPTANCE_RECEIPT_TYPE} requires approver_id and acceptance_reason.`,
        RISK_ACCEPTANCE_DOCS_URL,
      );
    }
    if (options.policyDecision !== "none") {
      throw new AsqavError(
        `risk_acceptance_requires_no_policy_decision: receipt_type=${RISK_ACCEPTANCE_RECEIPT_TYPE} records no policy evaluation; sign it with policy_decision='none'.`,
        RISK_ACCEPTANCE_DOCS_URL,
      );
    }
    if (!complianceMode) {
      throw new AsqavError(
        `risk_acceptance_requires_compliance_mode: receipt_type=${RISK_ACCEPTANCE_RECEIPT_TYPE} fields project into the signed receipt only under compliance_mode=true; passing compliance_mode=false would silently drop them.`,
        RISK_ACCEPTANCE_DOCS_URL,
      );
    }
    if (
      options.initiatorId !== undefined &&
      options.approverId !== undefined &&
      options.initiatorId === options.approverId
    ) {
      throw new AsqavError(
        `risk_acceptance_self_approval_guard: initiator_id equals approver_id; a self-approved risk acceptance is incoherent (got: ${String(options.approverId).slice(0, 64)})`,
        RISK_ACCEPTANCE_DOCS_URL,
      );
    }
  }
}

/** Receipt type carrying the code-authorship extension fields. */
const CODE_AUTHORSHIP_RECEIPT_TYPE = "protectmcp:lifecycle:code_authorship";

/**
 * Reject a malformed `authoredBy` before the HTTP roundtrip: a populated
 * `modelId` / `modelVersion` requires `attestationSource` so the claim is never
 * read as Asqav-verified
 */
function validateAuthoredBy(ab: AuthoredBy | undefined): void {
  if (ab === undefined) return;
  if (typeof ab !== "object" || ab === null || Array.isArray(ab)) {
    throw new AsqavError(
      `authored_by_not_object: authored_by must be an object naming the producer-asserted author of the change (got: ${JSON.stringify(ab).slice(0, 64)})`,
      CODE_AUTHORSHIP_DOCS_URL,
    );
  }
  const modelPresent = Boolean(ab.modelId) || Boolean(ab.modelVersion);
  if (modelPresent && (typeof ab.attestationSource !== "string" || ab.attestationSource.length === 0)) {
    throw new AsqavError(
      "authored_by_model_requires_attestation_source: a populated model_id / model_version requires authored_by.attestation_source so the machine-authorship claim is never read as Asqav-verified.",
      CODE_AUTHORSHIP_DOCS_URL,
    );
  }
}

/**
 * Reject malformed code-authorship receipts before the HTTP roundtrip, in
 * lockstep with the cloud validator. Every field is producer-asserted and
 * recorded, never verified
 */
function validateCodeAuthorship(options: SignOptions, complianceMode: boolean): void {
  if (options.changeDigest !== undefined && !SHA256_HEX_RE.test(options.changeDigest)) {
    throw new AsqavError(
      `change_digest_not_sha256_wire_form: must look like 'sha256:<64 lowercase hex>' (got: ${options.changeDigest.slice(0, 64)}).`,
      CODE_AUTHORSHIP_DOCS_URL,
    );
  }
  if (
    options.changeClass !== undefined
    && !(CODE_AUTHORSHIP_CHANGE_CLASS_NAMESPACE as readonly string[]).includes(options.changeClass)
  ) {
    throw new AsqavError(
      `code_authorship_change_class_invalid: change_class must be one of read|write|delete|execute|deploy (got: ${options.changeClass.slice(0, 64)}).`,
      CODE_AUTHORSHIP_DOCS_URL,
    );
  }
  validateAuthoredBy(options.authoredBy);
  const codeFieldsPresent = options.repoRef !== undefined
    || options.commitSha !== undefined
    || options.baseSha !== undefined
    || options.changeDigest !== undefined
    || options.changeRef !== undefined
    || options.changeApprovalRef !== undefined
    || options.changeClass !== undefined
    || options.authoredBy !== undefined;
  if (codeFieldsPresent && options.receiptType !== CODE_AUTHORSHIP_RECEIPT_TYPE) {
    throw new AsqavError(
      `code_authorship_fields_require_code_authorship_receipt: repo_ref / commit_sha / base_sha / change_digest / change_ref / change_approval_ref / change_class / authored_by are only valid on receipt_type=${CODE_AUTHORSHIP_RECEIPT_TYPE}.`,
      CODE_AUTHORSHIP_DOCS_URL,
    );
  }
  if (options.receiptType === CODE_AUTHORSHIP_RECEIPT_TYPE) {
    if (!options.repoRef || !options.commitSha) {
      throw new AsqavError(
        `code_authorship_missing_required_field: receipt_type=${CODE_AUTHORSHIP_RECEIPT_TYPE} requires repo_ref and commit_sha.`,
        CODE_AUTHORSHIP_DOCS_URL,
      );
    }
    if (options.policyDecision !== "none") {
      throw new AsqavError(
        `code_authorship_requires_no_policy_decision: receipt_type=${CODE_AUTHORSHIP_RECEIPT_TYPE} records no policy evaluation; sign it with policy_decision='none'.`,
        CODE_AUTHORSHIP_DOCS_URL,
      );
    }
    if (!complianceMode) {
      throw new AsqavError(
        `code_authorship_requires_compliance_mode: receipt_type=${CODE_AUTHORSHIP_RECEIPT_TYPE} fields project into the signed receipt only under compliance_mode=true; passing compliance_mode=false would silently drop them.`,
        CODE_AUTHORSHIP_DOCS_URL,
      );
    }
  }
}

/**
 * Derive `action_ref` locally when omitted under compliance mode, matching the
 * cloud's `hash_action` shape. Returns the caller's value verbatim otherwise
 */
function deriveActionRef(
  complianceMode: boolean,
  actionRef: string | undefined,
  actionType: string,
  context: Record<string, unknown>,
): string | undefined {
  if (!complianceMode || actionRef !== undefined) return actionRef;
  const action = { action_type: actionType, context };
  const hex = createHash("sha256").update(canonicalJson(action)).digest("hex");
  return `sha256:${hex}`;
}

/**
 * Wire format for every caller-supplied digest field. The cloud accepts the
 * same exact-match form, and the regex matches the helper outputs byte-for-byte
 */
const SHA256_HEX_RE = new RegExp(SDK_CONSTANTS.SHA256_HEX_PATTERN);

/**
 * Wire format for `tool_fingerprint`: 32 bare lowercase hex chars
 * (SHA-256[:32]), not the self-describing `sha256:<hex>` form the other digests
 * use
 */
const TOOL_FINGERPRINT_RE = new RegExp(SDK_CONSTANTS.TOOL_FINGERPRINT_PATTERN);

/**
 * Compute a deterministic 32-bare-hex fingerprint over `{tool_name, schema}`
 * per NSA CSI U/OO/6030316-26. Byte-deterministic under JCS so the SDK and
 * cloud agree
 */
export function computeToolFingerprint(
  toolName: string,
  toolSchema: Record<string, unknown> | undefined,
): string {
  const payload = canonicalJson({ tool_name: toolName, schema: toolSchema ?? {} });
  const hex = createHash("sha256").update(payload).digest("hex");
  return hex.slice(0, 32);
}

/**
 * Compute the canonical `sha256:<hex>` of a runtime configuration manifest,
 * byte-deterministic under JCS so two auditors with the same object produce
 * identical digests
 */
export function computeConfigManifestDigest(
  manifest: Record<string, unknown>,
): string {
  const hex = createHash("sha256").update(canonicalJson(manifest)).digest("hex");
  return `sha256:${hex}`;
}

/**
 * Compute the canonical `sha256:<hex>` of a CVE inventory snapshot,
 * byte-deterministic under JCS. Output matches `SHA256_HEX_RE` byte-for-byte
 */
export function computeCveInventoryDigest(cveList: unknown[]): string {
  const hex = createHash("sha256").update(canonicalJson(cveList)).digest("hex");
  return `sha256:${hex}`;
}

/**
 * Return a 24-hex-char value for the `nonce` wire field. The cloud refuses a
 * value a live signature for the same agent already holds, answering HTTP 409;
 * set the window it is scoped to with `validSeconds`
 */
export function generateNonce(): string {
  // Use Web Crypto (Node >=19 + browsers); avoids require("crypto") CJS shim in
  // the .mjs bundle
  const buf = new Uint8Array(12);
  globalThis.crypto.getRandomValues(buf);
  return Array.from(buf, (b) => b.toString(16).padStart(2, "0")).join("");
}

/**
 * Tack the optional non-IETF wire fields onto the body when supplied, filling
 * `nonce` when the caller omits one. Mutates `body` in place for parity with
 * the inline original
 */
function applyOptionalWireFields(
  body: Record<string, unknown>,
  options: SignOptions,
): void {
  if (options.coSigners && options.coSigners.length > 0) {
    body.co_signers = [...options.coSigners];
  }
  if (options.mandateId !== undefined) {
    body.mandate_id = options.mandateId;
  }
  body.nonce = options.nonce ?? generateNonce();
  // Convert an absolute expiresAt to a client-computed valid_seconds (cloud
  // owns time-binding)
  if (options.validSeconds !== undefined) {
    body.valid_seconds = options.validSeconds;
  } else if (options.expiresAt !== undefined) {
    const expiresAtMs = typeof options.expiresAt === "number"
      ? options.expiresAt * 1000
      : Date.parse(options.expiresAt);
    const seconds = Math.ceil((expiresAtMs - Date.now()) / 1000);
    body.valid_seconds = Math.max(1, seconds);
  }
  if (options.expectedExecutorPubkeyB64 !== undefined) {
    body.expected_executor_pubkey_b64 = options.expectedExecutorPubkeyB64;
  }
}

/**
 * Convert a camelCase `RiskSnapshot` to its snake_case wire object. Returns
 * undefined when no snapshot is supplied, so the field is omitted from the wire
 */
function riskSnapshotToWire(rs: RiskSnapshot | undefined): Record<string, unknown> | undefined {
  if (rs === undefined) return undefined;
  const wire: Record<string, unknown> = {
    snapshot_at: rs.snapshotAt,
    snapshot_source: rs.snapshotSource,
  };
  if (rs.epss !== undefined) wire.epss = rs.epss;
  if (rs.cvss !== undefined) wire.cvss = rs.cvss;
  if (rs.cvssVector !== undefined) wire.cvss_vector = rs.cvssVector;
  if (rs.kevListed !== undefined) wire.kev_listed = rs.kevListed;
  if (rs.cveIds !== undefined) wire.cve_ids = rs.cveIds;
  return wire;
}

/**
 * Convert a camelCase `AuthoredBy` to its snake_case wire object. Returns
 * undefined when no author is supplied, so the field is omitted from the wire
 */
function authoredByToWire(ab: AuthoredBy | undefined): Record<string, unknown> | undefined {
  if (ab === undefined) return undefined;
  const wire: Record<string, unknown> = {};
  if (ab.humanId !== undefined) wire.human_id = ab.humanId;
  if (ab.modelId !== undefined) wire.model_id = ab.modelId;
  if (ab.modelVersion !== undefined) wire.model_version = ab.modelVersion;
  if (ab.attestationSource !== undefined) wire.attestation_source = ab.attestationSource;
  return wire;
}

/**
 * Snake_case wire-key projection of the optional IETF fields that do not depend
 * on `complianceMode`. A const table so the `applyComplianceFields` loop stays
 * single-pass
 */
const IETF_OPTIONAL_FIELD_MAP: ReadonlyArray<{
  wire: string;
  read: (o: SignOptions) => unknown;
}> = [
  { wire: "sandbox_state", read: (o) => o.sandboxState },
  { wire: "iteration_id", read: (o) => o.iterationId },
  { wire: "risk_class", read: (o) => o.riskClass },
  { wire: "incident_class", read: (o) => o.incidentClass },
  { wire: "issuer_id", read: (o) => o.issuerId },
  { wire: "payload_digest", read: (o) => o.payloadDigest },
  { wire: "receipt_type", read: (o) => o.receiptType },
  { wire: "reason", read: (o) => o.reason },
  // NSA CSI U/OO/6030316-26 alignment (cloud 0.5.0).
  { wire: "result_digest", read: (o) => o.resultDigest },
  { wire: "config_manifest_digest", read: (o) => o.configManifestDigest },
  { wire: "cve_inventory_digest", read: (o) => o.cveInventoryDigest },
  { wire: "executable_hash", read: (o) => o.executableHash },
  { wire: "sbom_digest", read: (o) => o.sbomDigest },
  { wire: "slsa_provenance_pointer", read: (o) => o.slsaProvenancePointer },
  { wire: "supply_chain_pointer", read: (o) => o.supplyChainPointer },
  // Threat-framework taxonomy mappings (cloud 0.5.1+).
  { wire: "mitre_techniques", read: (o) => o.mitreTechniques },
  { wire: "mitre_atlas", read: (o) => o.mitreAtlas },
  { wire: "owasp_llm_top10", read: (o) => o.owaspLlmTop10 },
  { wire: "owasp_agentic_top10", read: (o) => o.owaspAgenticTop10 },
  { wire: "nist_ai_rmf", read: (o) => o.nistAiRmf },
  { wire: "iso_42001", read: (o) => o.iso42001 },
  { wire: "eu_ai_act_articles", read: (o) => o.euAiActArticles },
  { wire: "rfc3161_timestamp", read: (o) => o.rfc3161Timestamp },
  // Durable-anchoring quorum (cloud witness_policy extension).
  { wire: "witness_policy", read: (o) => o.witnessPolicy },
  // Risk-acceptance receipt extension fields (fenced to the receipt type).
  { wire: "approver_id", read: (o) => o.approverId },
  { wire: "initiator_id", read: (o) => o.initiatorId },
  { wire: "acceptance_reason", read: (o) => o.acceptanceReason },
  { wire: "accepted_at", read: (o) => o.acceptedAt },
  { wire: "supersedes", read: (o) => o.supersedes },
  { wire: "sarif_digest", read: (o) => o.sarifDigest },
  { wire: "finding_ref", read: (o) => o.findingRef },
  { wire: "approval_ref", read: (o) => o.approvalRef },
  { wire: "risk_snapshot", read: (o) => riskSnapshotToWire(o.riskSnapshot) },
  // Unfenced invocation pointer (see SignOptions comment)
  { wire: "invocation_ref", read: (o) => o.invocationRef },
  // Code-authorship receipt extension fields (fenced to the receipt type).
  { wire: "repo_ref", read: (o) => o.repoRef },
  { wire: "commit_sha", read: (o) => o.commitSha },
  { wire: "base_sha", read: (o) => o.baseSha },
  { wire: "change_digest", read: (o) => o.changeDigest },
  { wire: "change_ref", read: (o) => o.changeRef },
  { wire: "change_approval_ref", read: (o) => o.changeApprovalRef },
  { wire: "change_class", read: (o) => o.changeClass },
  { wire: "authored_by", read: (o) => authoredByToWire(o.authoredBy) },
  // Acknowledgment binding, fenced to the acknowledgment receipt
  { wire: "counterparty_binding", read: (o) => o.counterpartyBinding },
  {
    wire: "tool_fingerprint",
    read: (o) =>
      o.toolFingerprint
      ?? (o.toolName !== undefined && o.toolSchema !== undefined
        ? computeToolFingerprint(o.toolName, o.toolSchema)
        : undefined),
  },
];

/**
 * Project IETF Compliance Receipts profile fields onto the request body using
 * snake_case wire keys, then the decision / topology fields that depend on
 * `complianceMode`
 */
function applyComplianceFields(
  body: Record<string, unknown>,
  options: SignOptions,
  complianceMode: boolean,
  actionRef: string | undefined,
): void {
  if (complianceMode) body.compliance_mode = true;
  if (actionRef !== undefined) body.action_ref = actionRef;
  for (const { wire, read } of IETF_OPTIONAL_FIELD_MAP) {
    const value = read(options);
    if (value !== undefined) body[wire] = value;
  }
  applyDecisionFields(body, options, complianceMode);
}

/**
 * Attach `policy_decision`, the spec-shape `decision` mirror, and the
 * compliance-only `capture_topology`. Split out so `applyComplianceFields`
 * stays a flat loop
 */
function applyDecisionFields(
  body: Record<string, unknown>,
  options: SignOptions,
  complianceMode: boolean,
): void {
  if (options.policyDecision !== undefined) {
    body.policy_decision = options.policyDecision;
    if (complianceMode) {
      body.decision = mapPolicyDecisionToDecision(options.policyDecision);
    }
  }
  if (complianceMode && options.captureTopology !== undefined) {
    body.capture_topology = options.captureTopology;
  }
}

/** Wire shape returned by `POST /agents/:id/sign`. Defined once so the
 * response-shaping helper can be reused and type-checked. */
interface SignWireResponse {
  signature: string;
  signature_id: string;
  action_id: string;
  timestamp: string;
  verification_url: string;
  algorithm?: string;
  chain_hash?: string;
  record_hash?: string;
  required_co_signers?: string[];
  co_signatures?: Array<{ agent_id: string; signature: string; signed_at: string }>;
  countersign_url?: string;
  user_intent_verified?: boolean;
  compliance_mode?: boolean;
  previousReceiptHash?: string;
  previous_receipt_hash?: string;
  action_ref?: string;
  policy_digest?: string;
  receipt_type?: string;
  issuer_id?: string;
  policy_decision?: string;
  decision?: string;
  payload?: Record<string, unknown>;
  anchors?: AnchorEntry[];
}

function mapCoSignatures(entries: SignWireResponse["co_signatures"]): SignatureResponse["coSignatures"] {
  if (entries === undefined || entries === null) return undefined;
  return requireList(entries).map((s) => ({
    agentId: requireField<string>(s, "agent_id"),
    signature: requireField<string>(s, "signature"),
    signedAt: requireField<string>(s, "signed_at"),
  }));
}

/**
 * Shape the snake_case wire response into the camelCase
 * `SignatureResponse`. Prefers cloud-supplied `decision`, mapping from
 * `policy_decision` for older clouds
 */
function mapSignWireToResponse(data: SignWireResponse): SignatureResponse {
  // Some clouds nest these under `payload` instead of top level.
  // Read top level first, then fall back to the payload copy.
  const payload = requireObject(data).payload ?? {};
  const fromPayload = (key: string): string | undefined => {
    const v = payload[key];
    return typeof v === "string" ? v : undefined;
  };
  return {
    signature: requireField<string>(data, "signature"),
    signatureId: requireField<string>(data, "signature_id"),
    actionId: requireField<string>(data, "action_id"),
    timestamp: requireField<string>(data, "timestamp"),
    verificationUrl: requireField<string>(data, "verification_url"),
    algorithm: data.algorithm,
    chainHash: data.chain_hash ?? data.record_hash,
    requiredCoSigners: data.required_co_signers,
    coSignatures: mapCoSignatures(data.co_signatures),
    countersignUrl: data.countersign_url,
    userIntentVerified: optionalBoolean(data, "user_intent_verified"),
    complianceMode: optionalBoolean(data, "compliance_mode"),
    previousReceiptHash:
      data.previousReceiptHash ??
      data.previous_receipt_hash ??
      fromPayload("previousReceiptHash") ??
      fromPayload("previous_receipt_hash"),
    actionRef: data.action_ref ?? fromPayload("action_ref"),
    policyDigest: data.policy_digest,
    receiptType: data.receipt_type,
    issuerId: data.issuer_id,
    policyDecision: data.policy_decision as PolicyDecision | undefined,
    decision: (data.decision as Decision | undefined) ?? (
      data.compliance_mode
        ? mapPolicyDecisionToDecision(data.policy_decision)
        : undefined
    ),
    payload: data.payload,
    anchors: data.anchors,
  };
}

interface BuildSignBodyArgs {
  actionType: string;
  context: Record<string, unknown>;
  sessionId: string | null;
  agentId: string;
  userIntent?: UserIntent;
}

/** Canonical `sha256:<hex>` of a tool result; objects use JCS */
export function digestResultValue(
  result: Uint8Array | string | Record<string, unknown> | unknown[],
): string {
  const raw: Uint8Array = result instanceof Uint8Array
    ? result
    : typeof result === "string"
      ? utf8Bytes(result)
      : canonicalJson(result);
  return `sha256:${createHash("sha256").update(raw).digest("hex")}`;
}

async function buildSignBody(connection: Config, args: BuildSignBodyArgs): Promise<Record<string, unknown>> {
  if (connection.mode === "hash-only") {
    const canonical = canonicalizeAction(args.actionType, args.context);
    const payloadSize = canonical.byteLength;
    const salt = connection.orgSalt ?? undefined;
    const hex = salt
      ? createHmac("sha256", Buffer.from(salt)).update(canonical).digest("hex")
      : createHash("sha256").update(canonical).digest("hex");
    // Wire digest keeps the sha256:<32-byte hex> shape; hash_algo names the
    // keyedness
    const hashAlgo = salt ? "hmac-sha256" : "sha256";
    const digest = `sha256:${hex}`;
    const metadata: Record<string, unknown> = {
      agent_id: args.agentId,
      action_type: args.actionType,
    };
    if (args.sessionId !== null) metadata.session_id = args.sessionId;
    // Opt-in via underscored sentinel keys; nothing else from context travels.
    const ctx = args.context as Record<string, unknown>;
    if (typeof ctx._model_name === "string") metadata.model_name = ctx._model_name;
    if (typeof ctx._tool_name === "string") metadata.tool_name = ctx._tool_name;
    if (typeof ctx._parent_id === "string") metadata.parent_id = ctx._parent_id;
    for (const k of Object.keys(metadata)) {
      if (!HASH_ONLY_METADATA_WHITELIST.has(k)) delete metadata[k];
    }
    const hashBody: Record<string, unknown> = {
      action_type: args.actionType,
      hash: digest,
      hash_algo: hashAlgo,
      payload_size: payloadSize,
      metadata,
      session_id: args.sessionId,
    };
    if (args.userIntent !== undefined) hashBody.user_intent = args.userIntent;
    return hashBody;
  }
  const fullBody: Record<string, unknown> = {
    action_type: args.actionType,
    context: args.context,
    session_id: args.sessionId,
  };
  if (args.userIntent !== undefined) fullBody.user_intent = args.userIntent;
  return fullBody;
}

// === Destructive SQL augment-match helper ===

const _WRITE_SQL_PREFIX = "data:write:sql:";
const _DELETE_SQL_PREFIX = "data:delete:sql:";
// Matches destructive SQL verbs as whole words (non-letter boundary on each
// side)
const _DESTRUCTIVE_VERB_RE = /(?<![A-Za-z])(DELETE|DROP|TRUNCATE|ALTER|GRANT|REVOKE|REPLACE|COPY|UPSERT)(?![A-Za-z])/i;

/** The action type, plus a `data:delete:sql:` form if destructive */
function _actionCandidates(actionType: string): string[] {
  if (!actionType.startsWith(_WRITE_SQL_PREFIX)) return [actionType];
  const suffix = actionType.slice(_WRITE_SQL_PREFIX.length);
  if (_DESTRUCTIVE_VERB_RE.test(suffix)) {
    return [actionType, _DELETE_SQL_PREFIX + suffix];
  }
  return [actionType];
}

// Compared as given, like the API, and again trimmed and lowercased
function _matchesPattern(pattern: string, actionType: string): boolean {
  const folded = pattern.trim().toLowerCase();
  return (
    _actionCandidates(actionType).some((c) => globMatches(pattern, c)) ||
    _actionCandidates(actionType.trim().toLowerCase()).some((c) => globMatches(folded, c))
  );
}

/** Names of active policies that block; a malformed row throws. */
function blockingPolicies(policies: object[], actionType: string): unknown[] {
  const names: unknown[] = [];
  for (const row of policies) {
    const active = requireBoolean(row, "is_active");
    const pattern = requireField(row, "action_pattern");
    const action = requireField(row, "action");
    if (typeof pattern !== "string" || !pattern.trim()
      || typeof action !== "string" || !SDK_CONSTANTS.POLICY_ACTIONS.includes(action)) {
      throw wrongShape("policy without a usable action_pattern or action");
    }
    if (active && SDK_CONSTANTS.BLOCK_POLICY_ACTIONS.includes(action) && _matchesPattern(pattern, actionType)) {
      names.push((row as { name?: unknown }).name ?? "unknown");
    }
  }
  return names;
}

// === Agent ===

interface AgentData {
  agent_id: string;
  name: string;
  public_key: string;
  key_id: string;
  algorithm: string;
  capabilities: string[];
  created_at: string | number;
}


let constructAgent: (data: AgentData, connection: Config) => Agent;

async function createAgentWithConnection(connection: Config, options: AgentCreateOptions): Promise<Agent> {
  const algorithm = options.algorithm ?? "ml-dsa-65";
  if (!isSupportedAlgorithm(algorithm)) {
    throw new AsqavError(
      `unsupported_algorithm: '${algorithm}'. Use one of: ${SUPPORTED_ALGORITHMS.join(", ")}`,
    );
  }
  const data = await requestWithConnection<AgentData>(connection, "POST", "/agents/create", {
    name: options.name,
    algorithm,
    capabilities: options.capabilities ?? [],
  });
  return constructAgent(data, connection);
}

async function getAgentWithConnection(connection: Config, agentId: string): Promise<Agent> {
  const data = await requestWithConnection<AgentData>(
    connection,
    "GET",
    `/agents/${pathSegment(agentId)}`,
  );
  return constructAgent(data, connection);
}

function preflightExplanation(
  cleared: boolean, checksComplete: boolean, agentActive: boolean,
  policyAllowed: boolean, reasons: string[],
): string {
  let explanation: string;
  if (cleared) {
    explanation = "Allowed: agent is active and action is permitted by policy";
  } else if (!checksComplete) {
    explanation = `Blocked: could not verify (${reasons.join("; ")})`;
  } else if (!agentActive && reasons.includes("agent is revoked")) {
    explanation = "Blocked: agent has been revoked";
  } else if (!agentActive && reasons.some((r) => r.startsWith("agent is suspended"))) {
    const suspendReason = reasons.find((r) => r.startsWith("agent is suspended")) ?? "";
    explanation = `Blocked: ${suspendReason}`;
  } else if (!policyAllowed) {
    explanation = "Blocked: action not permitted by current policy rules";
  } else {
    explanation = reasons.length ? `Blocked: ${reasons.join("; ")}` : "Blocked";
  }
  return explanation;
}

export class Agent {
  static {
    constructAgent = (data, connection) => new Agent(data, connection);
  }

  readonly #connection: Config;
  readonly agentId: string;
  readonly name: string;
  readonly publicKey: string;
  readonly keyId: string;
  readonly algorithm: string;
  readonly capabilities: string[];
  readonly createdAt: string | number;
  private sessionId: string | null = null;

  private constructor(data: AgentData, connection: Config) {
    this.#connection = connection;
    this.agentId = requireField<string>(data, "agent_id");
    this.name = requireField<string>(data, "name");
    this.publicKey = requireField<string>(data, "public_key");
    this.keyId = requireField<string>(data, "key_id");
    this.algorithm = requireField<string>(data, "algorithm");
    this.capabilities = data.capabilities ?? [];
    this.createdAt = requireField<string | number>(data, "created_at");
  }

  /** Internal: rebuild an Agent from a server payload. */
  static attach(data: AgentData): Agent {
    return new Agent(data, config);
  }

  static async create(options: AgentCreateOptions): Promise<Agent> {
    return createAgentWithConnection(config, options);
  }

  static async get(agentId: string): Promise<Agent> {
    return getAgentWithConnection(config, agentId);
  }

  /**
   * Acknowledge a peer's receipt, binding its exact bytes; receiptRef
   * defaults to the envelope's signature_id. See README "Agent to agent".
   */
  async acknowledge(
    peerReceipt: Record<string, unknown>,
    options: {
      receiptRef?: string;
      actionType?: string;
      context?: Record<string, unknown>;
      expectAckFrom?: string;
      transportLabel?: string;
      profileVersion?: string;
      terms?: Record<string, unknown>;
    } = {},
  ): Promise<SignatureResponse> {
    const ref = options.receiptRef ?? peerReceipt.signature_id;
    if (typeof ref !== "string" || !ref) {
      throw new AsqavError("receipt_ref is required: pass the peer receipt's signature_id");
    }
    const counterpartyBinding = computeCounterpartyBinding(peerReceipt, {
      receiptRef: ref,
      expectAckFrom: options.expectAckFrom,
      transportLabel: options.transportLabel,
      profileVersion: options.profileVersion,
      terms: options.terms,
    });
    return this.sign({
      actionType: options.actionType ?? "a2a:acknowledge",
      context: options.context,
      complianceMode: true,
      receiptType: ACKNOWLEDGMENT_RECEIPT_TYPE,
      counterpartyBinding,
      result: peerReceipt,
    });
  }

  async sign(options: SignOptions): Promise<SignatureResponse> {
    const connection = this.#connection;
    const initialContext = surfaceKwargsIntoContext(options);
    const afterHookContext = _dispatchBefore(options.actionType, initialContext);
    const complianceMode = options.complianceMode !== false;

    // Opt-in schema validation + normalization. Runs after hook
    // dispatch so the validated form is what gets signed
    let finalContext = afterHookContext;
    if (options.contextSchema !== undefined) {
      const schema = options.contextSchema;
      if (typeof schema === "function") {
        schema(finalContext ?? {});
      } else {
        validateContextSchema(finalContext, schema);
      }
      finalContext = normalizeContext(finalContext) ?? finalContext;
    }

    // Pluggable detector gate. Runs after schema normalize;
    // DetectorBlockedError is thrown on deny
    const _detectorRecords = await runDetectors(options.actionType, finalContext);
    if (_detectorRecords.length > 0) {
      // Stamp verdicts into context so they travel inside the signed body.
      finalContext = { ...(finalContext ?? {}), _detectors: _detectorRecords };
    }

    // Default-send the outcome: explicit resultDigest wins, else digest result
    const digestsResult = options.resultDigest === undefined && options.result !== undefined;
    const safeResult = digestsResult
      ? options.result instanceof Uint8Array ? options.result : toJsonSafeResult(options.result)
      : undefined;
    const { contextSchema: _schema, ...sentOptions } = options;
    refuseLoneSurrogate({ ...sentOptions, context: finalContext, result: safeResult });
    const effectiveOptions = digestsResult
      ? { ...options, resultDigest: digestResultValue(safeResult as never) }
      : options;

    validateSignOptions(effectiveOptions, complianceMode);

    const actionRef = deriveActionRef(
      complianceMode,
      effectiveOptions.actionRef,
      effectiveOptions.actionType,
      finalContext,
    );

    const body = await buildSignBody(connection, {
      actionType: options.actionType,
      context: finalContext,
      sessionId: this.sessionId,
      agentId: this.agentId,
      userIntent: options.userIntent,
    });
    applyOptionalWireFields(body, effectiveOptions);
    applyComplianceFields(body, effectiveOptions, complianceMode, actionRef);

    const data = await requestWithConnection<SignWireResponse>(
      connection,
      "POST",
      `/agents/${pathSegment(this.agentId)}/sign`,
      body,
    );
    const response = mapSignWireToResponse(data);
    _dispatchAfter(options.actionType, response);
    return response;
  }

  /** Sign a follow-up result receipt linked by actionRef to an earlier one */
  async attachResult(
    actionRef: string,
    result: Uint8Array | string | Record<string, unknown> | unknown[],
    options?: {
      actionType?: string;
      toolName?: string;
      resultDigest?: string;
      complianceMode?: boolean;
    },
  ): Promise<SignatureResponse> {
    return this.sign({
      actionType: options?.actionType ?? "protectmcp:observation",
      result: result,
      resultDigest: options?.resultDigest,
      receiptType: "protectmcp:observation:result_bound",
      actionRef: actionRef,
      toolName: options?.toolName,
      complianceMode: options?.complianceMode,
    });
  }

  async countersign(signatureId: string): Promise<SignatureResponse> {
    const data = await requestWithConnection<{
      signature: string;
      signature_id: string;
      action_id: string;
      timestamp: string;
      verification_url: string;
      algorithm?: string;
      chain_hash?: string;
      record_hash?: string;
      required_co_signers?: string[];
      co_signatures?: Array<{ agent_id: string; signature: string; signed_at: string }>;
      countersign_url?: string;
      user_intent_verified?: boolean;
    }>(
      this.#connection,
      "POST",
      `/agents/${pathSegment(this.agentId)}/countersign/${pathSegment(signatureId)}`,
      {},
    );

    return {
      signature: requireField<string>(data, "signature"),
      signatureId: requireField<string>(data, "signature_id"),
      actionId: requireField<string>(data, "action_id"),
      timestamp: requireField<string>(data, "timestamp"),
      verificationUrl: requireField<string>(data, "verification_url"),
      algorithm: data.algorithm,
      chainHash: data.chain_hash ?? data.record_hash,
      requiredCoSigners: data.required_co_signers,
      coSignatures: mapCoSignatures(data.co_signatures),
      countersignUrl: data.countersign_url,
      userIntentVerified: optionalBoolean(data, "user_intent_verified"),
    };
  }

  async startSession(): Promise<SessionResponse> {
    const data = await requestWithConnection<object>(
      this.#connection, "POST", "/sessions/", { agent_id: this.agentId },
    );
    const session = sessionResponse(data);
    this.sessionId = session.sessionId;
    return session;
  }

  async endSession(options: { status?: string } = {}): Promise<SessionResponse> {
    if (!this.sessionId) {
      throw new AsqavError("No active session");
    }
    const sessionId = this.sessionId;
    const data = await requestWithConnection<object>(
      this.#connection, "PATCH", `/sessions/${pathSegment(sessionId)}`, {
      status: options.status ?? "completed",
    });
    const session = sessionResponse(data, sessionId);
    this.sessionId = null;
    return session;
  }

  async revoke(options: { reason?: string } = {}): Promise<void> {
    await requestWithConnection(this.#connection, "POST", `/agents/${pathSegment(this.agentId)}/revoke`, {
      reason: options.reason ?? "manual",
    });
  }

  /**
   * Pre-flight check combining revocation/suspension status and
   * policy. Fail-closed: an incomplete sub-check leaves checksComplete and
   * cleared false, so a fetch error never clears
   */
  async preflight(actionType: string): Promise<PreflightResult> {
    let agentActive = true;
    let policyAllowed = true;
    let checksComplete = true;
    const reasons: string[] = [];

    try {
      const status = await requestWithConnection<{ revoked?: boolean; suspended?: boolean; suspended_reason?: string }>(
        this.#connection,
        "GET",
        `/agents/${pathSegment(this.agentId)}/status`,
      );
      if (typeof status !== "object" || status === null || Array.isArray(status)) {
        // A non-object response is anomalous, so fail closed instead of
        // reading revoked/suspended as undefined and clearing the agent.
        checksComplete = false;
        reasons.push("status check failed (unexpected response) - could not verify");
      } else {
        if (status.revoked === true) {
          agentActive = false;
          reasons.push("agent is revoked");
        }
        if (status.suspended === true) {
          agentActive = false;
          const suffix = status.suspended_reason ? ` (${status.suspended_reason})` : "";
          reasons.push(`agent is suspended${suffix}`);
        }
        if (typeof status.revoked !== "boolean" || typeof status.suspended !== "boolean") {
          checksComplete = false;
          reasons.push("status check failed (revoked or suspended is not a boolean) - could not verify");
        }
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      checksComplete = false;
      reasons.push(`status check failed (${msg}) - could not verify`);
    }

    try {
      const policies = await requestWithConnection<object[]>(this.#connection, "GET", "/policies");
      if (!Array.isArray(policies)) {
        // A non-list response is anomalous, so fail closed instead of
        // silently clearing on an empty iteration.
        checksComplete = false;
        reasons.push("policy check failed (unexpected response) - could not verify");
      } else {
        for (const name of blockingPolicies(policies, actionType)) {
          policyAllowed = false;
          reasons.push(`blocked by policy: ${name}`);
        }
      }
    } catch (err) {
      const msg = err instanceof Error ? err.message : String(err);
      checksComplete = false;
      reasons.push(`policy check failed (${msg}) - could not verify`);
    }

    const cleared = agentActive && policyAllowed && checksComplete;
    const explanation = preflightExplanation(cleared, checksComplete, agentActive, policyAllowed, reasons);

    return { cleared, agentActive, policyAllowed, reasons, explanation, checksComplete };
  }
}

/** Create Agents with one connection without changing the module default. */
export class AsqavClient {
  readonly #connection: Config;

  /** Resolve local configuration; Agent methods perform HTTP. */
  constructor(options: InitOptions = {}) {
    this.#connection = resolveConnection(options, resolveApiBase());
  }

  createAgent(options: AgentCreateOptions): Promise<Agent> {
    return createAgentWithConnection(this.#connection, options);
  }

  getAgent(agentId: string): Promise<Agent> {
    return getAgentWithConnection(this.#connection, agentId);
  }
}

// === Standalone functions ===

type AnchorFields = Partial<
  Pick<
    VerificationDetail,
    | "signatureValid"
    | "validationLabel"
    | "anchorValidOts"
    | "anchorValidRfc3161"
    | "anchorStatusOts"
    | "anchorStatusRfc3161"
  >
>;

const ANCHOR_WAIT_LABELS = new Set(["valid", "anchor_pending", "anchor_pending_no_cryptographic_proof"]);
// Cloud pass labels with verified false (asqav routes/verify.py:1340)
const PASS_LABELS = new Set(["valid_commitment_not_rederivable"]);

/** @internal - accepted, or the signature holds and only the anchor waits. */
export function _signatureValid(r: { verified: boolean; verificationDetail?: AnchorFields }): boolean {
  if (r.verified === true) return true;
  const d = r.verificationDetail;
  const label = d?.validationLabel ?? "";
  return d?.signatureValid === true && (PASS_LABELS.has(label) || ANCHOR_WAIT_LABELS.has(label));
}

/** @internal - anchor state: confirmed, invalid, pending, none, unknown. */
export function _anchorState(d?: AnchorFields): string {
  if (!d) return "unknown";
  const statuses: unknown[] = [d.anchorStatusOts, d.anchorStatusRfc3161];
  if (statuses.includes("invalid") || d.validationLabel === "anchor_invalid") return "invalid";
  if (d.anchorValidOts === true || d.anchorValidRfc3161 === true) return "confirmed";
  const label: unknown = d.validationLabel;
  if (statuses.some(Boolean) || (typeof label === "string" && label.startsWith("anchor_pending"))) return "pending";
  return "none";
}

export async function verifySignature(signatureId: string): Promise<VerificationResponse> {
  const data = await request<{
    signature_id: string;
    agent_id: string;
    agent_name?: string;
    action_id?: string;
    action_type?: string;
    payload?: unknown;
    signature?: string;
    algorithm: string;
    signed_at: string;
    verified: boolean;
    verification_url?: string;
    verification_detail?: {
      signer_key_match: boolean;
      signature_valid: boolean;
      algorithm_match: boolean;
      agent_active: boolean;
      validation_label: string;
      signed_at_skew_seconds?: number;
      chain_valid?: boolean;
      anchor_valid_ots?: boolean;
      anchor_valid_rfc3161?: boolean;
      anchor_status_ots?: "valid" | "pending" | "invalid";
      anchor_status_rfc3161?: "valid" | "pending" | "invalid";
      missing_fields?: string[];
      policy_digest_resolved?: boolean;
      duplicate_emission_candidate?: boolean | string;
      regimes_satisfied?: string[];
    };
    execution_evidence?: {
      present: boolean;
      label: string;
      result_digest?: string | null;
      result_bound?: boolean;
      none_by_design?: boolean;
    };
    type?: string;
    bitcoin_anchor?: {
      status: string;
      anchor_tx_ref?: string | null;
      anchor_block_height?: number | null;
    };
    signature_envelope?: { alg: string; kid: string } & Record<string, string>;
    anchors?: Array<
      {
        type: "opentimestamps" | "rfc3161" | string;
        value: string;
      } & Record<string, unknown>
    >;
    algorithm_registry_version?: string;
  }>("GET", `/verify/${pathSegment(signatureId)}`);

  return {
    signatureId: requireField<string>(data, "signature_id"),
    agentId: requireField<string>(data, "agent_id"),
    agentName: data.agent_name,
    actionId: data.action_id,
    actionType: data.action_type,
    payload: data.payload,
    signature: data.signature,
    algorithm: requireField<string>(data, "algorithm"),
    signedAt: requireField<string>(data, "signed_at"),
    verified: requireBoolean(data, "verified"),
    verificationUrl: data.verification_url,
    verificationDetail: data.verification_detail
      ? {
          signerKeyMatch: requireBoolean(data.verification_detail, "signer_key_match"),
          signatureValid: requireBoolean(data.verification_detail, "signature_valid"),
          algorithmMatch: requireBoolean(data.verification_detail, "algorithm_match"),
          agentActive: requireBoolean(data.verification_detail, "agent_active"),
          validationLabel: data.verification_detail.validation_label,
          signedAtSkewSeconds: data.verification_detail.signed_at_skew_seconds,
          chainValid: optionalBoolean(data.verification_detail, "chain_valid"),
          anchorValidOts: optionalBoolean(data.verification_detail, "anchor_valid_ots"),
          anchorValidRfc3161: optionalBoolean(data.verification_detail, "anchor_valid_rfc3161"),
          anchorStatusOts: data.verification_detail.anchor_status_ots,
          anchorStatusRfc3161: data.verification_detail.anchor_status_rfc3161,
          missingFields: data.verification_detail.missing_fields,
          policyDigestResolved: optionalBoolean(data.verification_detail, "policy_digest_resolved"),
          duplicateEmissionCandidate: optionalBoolean(data.verification_detail, "duplicate_emission_candidate"),
          regimesSatisfied: data.verification_detail.regimes_satisfied,
        }
      : undefined,
    executionEvidence: data.execution_evidence
      ? {
          present: requireBoolean(data.execution_evidence, "present"),
          label: data.execution_evidence.label,
          resultDigest: data.execution_evidence.result_digest,
          resultBound: optionalBoolean(data.execution_evidence, "result_bound"),
          noneByDesign: optionalBoolean(data.execution_evidence, "none_by_design"),
        }
      : undefined,
    type: data.type,
    bitcoinAnchor: data.bitcoin_anchor
      ? {
          status: data.bitcoin_anchor.status,
          anchorTxRef: data.bitcoin_anchor.anchor_tx_ref,
          anchorBlockHeight: data.bitcoin_anchor.anchor_block_height,
        }
      : undefined,
    signatureEnvelope: data.signature_envelope,
    anchors: data.anchors,
    algorithmRegistryVersion: data.algorithm_registry_version,
  };
}

/**
 * Publicly verify a receipt by id; no API key or `init()` required. Recomputes
 * `chainHash` locally so the chain link stays reproducible offline
 */
export async function verify(signatureId: string): Promise<{
  verified: boolean;
  /** Signature validity apart from anchoring; true on a fresh receipt. */
  signatureValid: boolean;
  /** Anchor state: confirmed, pending, invalid, none or unknown. */
  anchor: string;
  agentId: string;
  agentName?: string;
  signatureId: string;
  algorithm: string;
  verificationUrl?: string;
  chainHash: string | null;
}> {
  if (!isAllowedServiceUrl(config.baseUrl)) {
    throw new AsqavError(
      `API base URL must use https:// (http:// is allowed only for loopback hosts): ${config.baseUrl}`,
    );
  }
  const url = `${config.baseUrl.replace(/\/+$/, "")}/verify/${pathSegment(signatureId)}`;
  let response: Response;
  try {
    response = await fetch(url, {
      headers: { Accept: "application/json", ...userAgentHeaders() },
      redirect: "error",
    });
  } catch (err) {
    throw new AsqavConnectionError(url, err);
  }
  if (!isSameOrigin(url, response.url)) {
    throw new AsqavError(`Refusing response redirected away from ${url}`);
  }
  if (response.status >= 300 && response.status < 400) {
    throw new AsqavError(`Refusing redirect from ${url} (HTTP ${response.status})`);
  }
  if (response.status === 404) throw new APIError("Signature not found", 404);
  if (response.status >= 400) {
    const text = await response.text().catch((err: unknown) => "error body could not be read: " + String(err));
    throw new APIError(_errorMessage(response.status, text), response.status);
  }
  const data = await responseJson<{
    signature_id: string;
    agent_id: string;
    agent_name?: string;
    algorithm: string;
    verified: boolean;
    verification_url?: string;
    payload?: unknown;
    verification_detail?: {
      signature_valid?: boolean;
      validation_label?: string;
      anchor_valid_ots?: boolean;
      anchor_valid_rfc3161?: boolean;
      anchor_status_ots?: "valid" | "pending" | "invalid";
      anchor_status_rfc3161?: "valid" | "pending" | "invalid";
    };
  }>(response);
  const vd = requireObject(data).verification_detail;
  const detail = vd
    ? {
        signatureValid: optionalBoolean(vd, "signature_valid"),
        validationLabel: vd.validation_label,
        anchorValidOts: optionalBoolean(vd, "anchor_valid_ots"),
        anchorValidRfc3161: optionalBoolean(vd, "anchor_valid_rfc3161"),
        anchorStatusOts: vd.anchor_status_ots,
        anchorStatusRfc3161: vd.anchor_status_rfc3161,
      }
    : undefined;
  const payload = data.payload;
  const chainHash =
    payload !== null && typeof payload === "object" && !Array.isArray(payload)
      ? deriveChainHash(payload as Record<string, unknown>)
      : null;
  const verified = requireBoolean(data, "verified");
  return {
    verified,
    signatureValid: _signatureValid({ verified, verificationDetail: detail }),
    anchor: _anchorState(detail),
    agentId: requireField<string>(data, "agent_id"),
    agentName: data.agent_name,
    signatureId: requireField<string>(data, "signature_id"),
    algorithm: requireField<string>(data, "algorithm"),
    verificationUrl: data.verification_url,
    chainHash,
  };
}

/**
 * Post the executor side of an action, signed over the canonical `{applied_at,
 * error_code, outcome, signature_id}`. An unpinned executor key is rejected
 * with 403
 */
export async function postAppliedAttestation(
  options: AppliedAttestationOptions,
): Promise<AppliedAttestationResponse> {
  const data = await request<{
    signature_id: string;
    applied_attestation: {
      applied_at: string;
      outcome: string;
      error_code: string | null;
      executor_pubkey_b64: string;
      executor_algorithm: string;
      signature_b64: string;
    };
  }>("POST", `/signatures/${pathSegment(options.signatureId)}/applied-attestation`, {
    applied_at: options.appliedAt,
    outcome: options.outcome,
    error_code: options.errorCode ?? null,
    executor_pubkey_b64: options.executorPubkeyB64,
    executor_algorithm: options.executorAlgorithm,
    signature_b64: options.signatureB64,
  });
  const attestation = requireField<typeof data.applied_attestation>(data, "applied_attestation");
  return {
    signatureId: requireField<string>(data, "signature_id"),
    appliedAttestation: {
      appliedAt: requireField<string>(attestation, "applied_at"),
      outcome: requireField<string>(attestation, "outcome"),
      // error_code's value is nullable by design (null = no error); only
      // an entirely absent key is the missing-field bug.
      errorCode: requireField<string | null>(attestation, "error_code"),
      executorPubkeyB64: requireField<string>(attestation, "executor_pubkey_b64"),
      executorAlgorithm: requireField<string>(attestation, "executor_algorithm"),
      signatureB64: requireField<string>(attestation, "signature_b64"),
    },
  };
}

/**
 * List rejected sign / verify / replay attempts for the caller's org. Public
 * verify rejections (org NULL) are filtered out by design
 */
export async function listRejectedAttempts(
  options: ListRejectedAttemptsOptions = {},
): Promise<RejectedAttemptList> {
  const params = new URLSearchParams();
  if (options.failureReason) params.set("failure_reason", options.failureReason);
  if (options.agentId) params.set("agent_id", options.agentId);
  if (options.hours !== undefined) params.set("hours", String(options.hours));
  if (options.limit !== undefined) params.set("limit", String(options.limit));
  if (options.offset !== undefined) params.set("offset", String(options.offset));
  const query = params.toString();
  const path = query
    ? `/observability/rejected-attempts?${query}`
    : "/observability/rejected-attempts";

  const data = await request<{
    items: Array<{
      id: number;
      created_at: string;
      organization_id: string | null;
      agent_id: string | null;
      endpoint: string;
      action_type: string | null;
      failure_reason: string;
      status_code: number;
      supplied_signer_key: string | null;
      supplied_signature_prefix: string | null;
      ip: string | null;
      user_agent: string | null;
      request_id: string | null;
      detail: string | null;
    }>;
    total: number;
    limit: number;
    offset: number;
  }>("GET", path);

  return {
    total: requireField<number>(data, "total"),
    limit: requireField<number>(data, "limit"),
    offset: requireField<number>(data, "offset"),
    items: requireList(requireField<typeof data.items>(data, "items")).map((r) => ({
      id: requireField<number>(r, "id"),
      createdAt: r.created_at,
      organizationId: r.organization_id,
      agentId: r.agent_id,
      endpoint: r.endpoint,
      actionType: r.action_type,
      failureReason: r.failure_reason,
      statusCode: r.status_code,
      suppliedSignerKey: r.supplied_signer_key,
      suppliedSignaturePrefix: r.supplied_signature_prefix,
      ip: r.ip,
      userAgent: r.user_agent,
      requestId: r.request_id,
      detail: r.detail,
    })),
  };
}

export async function listSessions(
  options: ListSessionsOptions = {},
): Promise<SessionResponse[]> {
  const params = new URLSearchParams();
  if (options.limit !== undefined) params.set("limit", String(options.limit));
  if (options.status) params.set("status", options.status);
  if (options.agentId) params.set("agent_id", options.agentId);

  const query = params.toString();
  const path = query ? `/sessions/?${query}` : "/sessions/";
  const data = await requestWithConnection<object[]>(config, "GET", path, undefined, []);
  return requireList(data).map((row) => sessionResponse(row));
}

export async function exportAuditJson(
  options: ExportAuditOptions = {},
): Promise<unknown> {
  const params = new URLSearchParams();
  if (options.startDate) params.set("start_date", options.startDate);
  if (options.endDate) params.set("end_date", options.endDate);
  if (options.agentId) params.set("agent_id", options.agentId);
  const query = params.toString();
  const path = query ? `/export/json?${query}` : "/export/json";
  return request<unknown>("GET", path);
}

// === Offline / air-gapped verification helpers ===

const DEFAULT_JWKS_URL = "https://api.asqav.com/.well-known/jwks.json";

/**
 * Fetch the Asqav public JWKS directory as a plain object; snapshot it before
 * going air-gapped and pass it to `verifyReceiptOffline`. Defaults to the
 * public api.asqav.com URL
 */
export async function fetchJwks(url: string = DEFAULT_JWKS_URL): Promise<Record<string, unknown>> {
  if (!isAllowedServiceUrl(url, { allowLoopback: false })) {
    throw new AsqavError(`fetchJwks requires an https URL (got ${url})`);
  }
  const res = await fetch(url, {
    headers: { Accept: "application/json" },
    redirect: "error",
  });
  if (!isSameOrigin(url, res.url)) {
    throw new AsqavError(`fetchJwks: refusing response redirected away from ${url}`);
  }
  if (res.status >= 300 && res.status < 400) {
    throw new AsqavError(`fetchJwks: refusing redirect from ${url} (HTTP ${res.status})`);
  }
  if (!res.ok) throw new Error(`fetchJwks: HTTP ${res.status} from ${url}`);
  return requireObject(await responseJson<Record<string, unknown>>(res));
}

import { ADAPTERS as _ADAPTERS, verify as _oracleVerify } from "./verifier/index.js";
import { detect as _detect, refuseInput as _refuseInput } from "./verifier/core.js";
import { normaliseEnvelope as _normaliseEnvelope } from "./verifier/vrShim.js";
import { parseJsonPreservingFloats as _parseRaw, parsedNegativeZeroPath as _negZeroPath } from "./verifier/canonical.js";
import type { VerifyResult } from "./verifier/core.js";

// True when the receipt binds its origin under the scope that hashes it
function _hashesOrigin(receipt: Record<string, unknown> | null | undefined): boolean {
  const env = receipt == null ? {} : _normaliseEnvelope(receipt);
  const body = env.payload !== null && typeof env.payload === "object" ? (env.payload as Record<string, unknown>) : env;
  const cpb = body.counterparty_binding as Record<string, unknown> | null | undefined;
  return cpb !== null && typeof cpb === "object" && cpb.scope === "envelope_minus_anchors";
}

// First -0 in the signed parts of a parsed input; jwks signs no number and an
// origin is hashed only under a dispatched scope
function _signedNegZero(name: string, input: Record<string, unknown>, receipt: Record<string, unknown> | null): string | null {
  if (name === "jwks") return null;
  if (name === "originating envelope") return _hashesOrigin(receipt) ? _negZeroPath(input) : null;
  const ad = _detect(input, _ADAPTERS);
  const parts = ad === null ? [input] : ad.signedParts(input, name === "predecessor");
  for (const part of parts) {
    const path = _negZeroPath(part);
    if (path !== null) return path;
  }
  return null;
}

/** Receipt-side input: raw JSON text (preferred) or an already-parsed object */
export type OfflineJsonInput = string | Record<string, unknown>;

/**
 * Verify a receipt fully offline against an in-memory JWKS snapshot. No network
 * call is made.
 *
 * Pass raw JSON text, not `JSON.parse` output: a parsed object has lost each
 * number's spelling (the README offline section lists what that changes).
 *
 * Reports 13 axes in this order: `structure`, `signature`, `chain`, `seq`,
 * `expiry`, `nonce`, `key_binding`, `counterparty`, `payload_digest`, `skew`,
 * `outer_copies`, `key_status`, `issuer_bind`. The Python
 * `verify_receipt_offline` reports the
 * same names in the same order. A receipt whose `structure` axis fails stops
 * there and reports fewer.
 *
 * `skew` is one of the 13 and it decides the verdict: an `issued_at` more than
 * 300 seconds ahead of the wall clock reports FAIL, and the verdict is
 * `unverified` with failure class `invalid`.
 *
 * `outer_copies` decides the verdict too. An Audit Pack entry restates signed
 * values as plain top-level members no signature covers; a copy that disagrees
 * with the signed payload reports FAIL, and the verdict is `unverified` with
 * failure class `invalid`.
 *
 * The anchor-binding axis is NOT evaluated here, by design and identically in
 * Python. A `verified` verdict therefore means the 13 axes above passed, NOT
 * that the receipt's anchors were checked: `anchors` sits outside the signed
 * bytes, so an altered envelope can move it without breaking the signature. The
 * standalone Python verifier also reports `issuer_key` and reports no `seq`.
 * Those three names are the whole vocabulary difference. Run `checkAnchors`
 * from the verifier entry point on the normalised envelope when you need it.
 * See docs/offline-verification.md.
 */
export function verifyReceiptOffline(
  receipt: OfflineJsonInput,
  jwks: OfflineJsonInput,
  predecessor?: OfflineJsonInput | null,
  originatingEnvelope?: OfflineJsonInput | null,
): VerifyResult {
  const inputs: Array<[string, OfflineJsonInput | null | undefined]> = [
    ["receipt", receipt], ["jwks", jwks], ["predecessor", predecessor], ["originating envelope", originatingEnvelope],
  ];
  const parsed: Array<Record<string, unknown> | null> = [];
  for (const [name, input] of inputs) {
    if (typeof input !== "string") {
      const zero = input == null ? null : _signedNegZero(name, input, parsed[0]);
      if (zero !== null) {
        return _refuseInput(
          `already-parsed ${name} carries -0 at ${zero}; JSON.parse cannot tell -0 from -0.0, pass the raw JSON text`,
        );
      }
      parsed.push(input ?? null);
      continue;
    }
    try {
      parsed.push(_parseRaw(input) as Record<string, unknown>);
    } catch (exc) {
      if (!(exc instanceof SyntaxError)) throw exc;
      return _refuseInput(`ingest=FAIL(terminal parse failure before any hashing: ${exc.message})`);
    }
  }
  const [r, k, p, o] = parsed;
  return _oracleVerify(r ?? {}, _ADAPTERS, k, p, Object.freeze({ originatingEnvelope: o ?? undefined }));
}

// === Internal config exposure for tests only ===

/** @internal - reset module state. Used in tests. */
export function _resetForTests(): void {
  explicitBase = null;
  config = Object.freeze({
    apiKey: null,
    baseUrl: resolveApiBase(),
    mode: "full-payload",
    orgSalt: null,
  });
}

/** @internal - inspect or override mode in tests. */
export function _setModeForTests(mode: Mode, orgSalt?: Uint8Array | null): void {
  config = Object.freeze({ ...config, mode, orgSalt: orgSalt == null ? null : new Uint8Array(orgSalt) });
}

/** @internal - read current mode in tests. */
export function _getModeForTests(): Mode {
  return config.mode;
}
