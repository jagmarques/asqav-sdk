/**
 * Acceptor-side admission control for an inbound peer receipt; a rule-for-rule
 * port of Python `asqav.acceptor`. Adds expiry, seq-downgrade and challenge
 * rules the verdict alone misses
 */

import { timingSafeEqual } from "node:crypto";

import { ADAPTERS } from "./verifier/index.js";
import {
  VERDICT_VERIFIED,
  VERDICT_VERIFIED_KEYED,
  verify,
  type FailureClass,
} from "./verifier/core.js";
import { parseJsonStrict } from "./verifier/canonical.js";
import type { KeyProvider } from "./verifier/adapter.js";
import { parseIsoMs } from "./verifier/vrShim.js";

/**
 * Which acceptor rule refused, or `"verifier"` when the receipt did not
 * verify
 */
export type AcceptorRule = "verifier" | "expiry" | "seq_downgrade" | "challenge";

/** Whether to admit an inbound action, and the single reason why not. */
export interface AcceptorDecision {
  accepted: boolean;
  reason: string;
  verdict: string;
  failureClass: FailureClass | null;
  /**
   * The earliest check that stopped the receipt, so a refusal points at one
   * edge
   */
  firstFailingEdge: string | null;
  rule: AcceptorRule | null;
}

export interface CheckPeerReceiptOptions {
  keyProvider?: KeyProvider;
  /** The last receipt this acceptor admitted from the same peer chain. */
  predecessor?: Record<string, unknown> | null;
  /** The nonce this acceptor issued for this exchange, if it issued one. */
  challenge?: string | null;
  /** Clock override; defaults to now. */
  now?: Date;
}

/**
 * `verified_keyed` is admissible: the peer's own keyed digest is internally
 * consistent, proving the same binding to the acceptor while not being
 * third-party re-derivable
 */
const ADMISSIBLE = new Set<string>([VERDICT_VERIFIED, VERDICT_VERIFIED_KEYED]);

// The verifier's pinned stamp grammar, so expiry refuses exactly what skew
// refuses on every engine; a zone-less stamp reads as UTC, matching Python
function parseStamp(raw: unknown): Date | null {
  const ms = parseIsoMs(raw);
  return ms === null ? null : new Date(ms);
}

/** True when the signing key travels in the receipt, not the key provider */
function usesInbandKey(receipt: Record<string, unknown>): boolean {
  const inlineKey = receipt.signerPublicKey;
  if (typeof inlineKey === "object" && inlineKey !== null && !Array.isArray(inlineKey)) {
    return true;
  }
  const proof = receipt.proof;
  const method =
    typeof proof === "object" && proof !== null && !Array.isArray(proof)
      ? (proof as Record<string, unknown>).verificationMethod
      : undefined;
  if (typeof method === "string" && method.startsWith("did:key:")) return true;
  const issuer = receipt.issuer;
  return typeof issuer === "string" && issuer.startsWith("did:key:");
}

function challengeMatches(answered: unknown, challenge: string): boolean {
  if (typeof answered !== "string") return false;
  const a = Buffer.from(answered, "utf-8");
  const b = Buffer.from(challenge, "utf-8");
  return a.length === b.length && timingSafeEqual(a, b);
}

function payloadOf(receipt: Record<string, unknown>): Record<string, unknown> {
  const p = receipt.payload;
  return typeof p === "object" && p !== null ? (p as Record<string, unknown>) : receipt;
}

/**
 * Decide whether an inbound action carrying `receipt` may be
 * admitted. `predecessor` is what lets seq and chain mean anything; refuses on
 * the first failing rule in a fixed order
 */
export function checkPeerReceipt(
  receipt: Record<string, unknown>,
  options: CheckPeerReceiptOptions = {},
): AcceptorDecision {
  const { keyProvider = null, predecessor = null, challenge = null, now } = options;
  const result = verify(receipt, ADAPTERS, keyProvider, predecessor, {
    evaluationTime: now?.getTime(),
  });

  if (!ADMISSIBLE.has(result.verdict)) {
    const edge = result.firstFailingEdge;
    return {
      accepted: false,
      reason: `peer receipt did not verify at ${edge ?? "an unnamed check"}`,
      verdict: result.verdict,
      failureClass: result.failureClass,
      firstFailingEdge: edge,
      rule: "verifier",
    };
  }

  if (usesInbandKey(receipt)) {
    return {
      accepted: false,
      reason: "peer receipt carries its own signing key, not one the acceptor trusts",
      verdict: result.verdict,
      failureClass: "unverifiable",
      firstFailingEdge: "signing_key",
      rule: "verifier",
    };
  }

  const payload = payloadOf(receipt);

  // Expiry, which the verdict deliberately does not carry
  const expiresAt = payload.expires_at;
  if (expiresAt !== undefined && expiresAt !== null) {
    const stamp = parseStamp(expiresAt);
    if (stamp === null) {
      return {
        accepted: false,
        reason: `unreadable expires_at ${JSON.stringify(expiresAt)}; refused rather than read as no expiry`,
        verdict: result.verdict,
        failureClass: "unverifiable",
        firstFailingEdge: "expiry",
        rule: "expiry",
      };
    }
    if ((now ?? new Date()).getTime() > stamp.getTime()) {
      return {
        accepted: false,
        reason: `peer receipt expired at ${String(expiresAt)}`,
        verdict: result.verdict,
        failureClass: "invalid",
        firstFailingEdge: "expiry",
        rule: "expiry",
      };
    }
  }

  // Non-native adapters report expiry on this axis and the verdict never
  // folds it, so admission must refuse what the axis failed
  const expiryAxis = result.axes.find((a) => a.axis === "expiry");
  if (expiryAxis !== undefined && expiryAxis.result !== "PASS") {
    return {
      accepted: false,
      reason: expiryAxis.note,
      verdict: result.verdict,
      failureClass: expiryAxis.failureClass ?? "invalid",
      firstFailingEdge: "expiry",
      rule: "expiry",
    };
  }

  // A peer that carried a counter and stopped is the one case where absence is
  // not the legacy case: it is the transition that makes a gap uncheckable.
  if (predecessor !== null && predecessor !== undefined) {
    const prevSeq = payloadOf(predecessor).seq;
    if (Number.isInteger(prevSeq) && !Number.isInteger(payload.seq)) {
      return {
        accepted: false,
        reason:
          `peer stopped emitting seq after ${String(prevSeq)}; contiguity cannot ` +
          "be checked across this link",
        verdict: result.verdict,
        failureClass: "unverifiable",
        firstFailingEdge: "seq",
        rule: "seq_downgrade",
      };
    }
  }

  // A challenge that goes unanswered proved nothing, so requiring it is the
  // whole point of having issued one.
  if (challenge !== null && challenge !== undefined) {
    const answered = payload.challenge_nonce;
    if (answered === undefined || answered === null) {
      return {
        accepted: false,
        reason: "acceptor issued a challenge and the receipt answers none",
        verdict: result.verdict,
        failureClass: "unverifiable",
        firstFailingEdge: "challenge_nonce",
        rule: "challenge",
      };
    }
    if (!challengeMatches(answered, challenge)) {
      return {
        accepted: false,
        reason: "receipt answers a different challenge than the one issued",
        verdict: result.verdict,
        failureClass: "invalid",
        firstFailingEdge: "challenge_nonce",
        rule: "challenge",
      };
    }
  }

  return {
    accepted: true,
    reason: "peer receipt verified and satisfies every acceptor rule",
    verdict: result.verdict,
    failureClass: null,
    firstFailingEdge: null,
    rule: null,
  };
}

// --- Connect/Express adapter: wrapper only, no dependency on either. The
// decision stays in checkPeerReceipt, so mounting this and calling it directly
// agree

/** Header the peer presents its receipt in, JSON or base64-of-JSON. */
export const DEFAULT_RECEIPT_HEADER = "x-asqav-receipt";

/**
 * Encode a receipt for the `x-asqav-receipt` header: base64 JSON, one token.
 * Pass it as received; a JSON.parse round trip can change float spellings.
 */
export function encodeReceiptHeader(receipt: Record<string, unknown>): string {
  return Buffer.from(JSON.stringify(receipt), "utf-8").toString("base64");
}

/** Parse a receipt header, accepting raw JSON or base64-wrapped JSON. */
function decodeReceipt(raw: string): Record<string, unknown> | null {
  const attempt = (text: string): Record<string, unknown> | null => {
    try {
      // Strict loader: bare JSON.parse would round out-of-domain integers
      const parsed: unknown = parseJsonStrict(text);
      return typeof parsed === "object" && parsed !== null && !Array.isArray(parsed)
        ? (parsed as Record<string, unknown>)
        : null;
    } catch {
      return null;
    }
  };
  const direct = attempt(raw.trim());
  if (direct !== null) return direct;
  try {
    return attempt(Buffer.from(raw, "base64").toString("utf-8"));
  } catch {
    return null;
  }
}

export interface AcceptorMiddlewareOptions {
  keyProvider?: KeyProvider;
  header?: string;
  /** The last receipt admitted from the same peer chain. */
  predecessorFor?: (receipt: Record<string, unknown>) => Record<string, unknown> | null;
  /** The nonce this acceptor issued for the exchange, if any. */
  challengeFor?: (receipt: Record<string, unknown>) => string | null;
  statusCode?: number;
  exemptPaths?: readonly string[];
}

interface AcceptorRequest {
  headers?: Record<string, unknown>;
  path?: string;
  url?: string;
}

interface AcceptorResponse {
  status: (code: number) => { json: (body: unknown) => unknown };
  locals?: Record<string, unknown>;
}

/**
 * Connect/Express middleware refusing a request whose peer receipt is not
 * admissible. Fails CLOSED (no receipt is refused); `predecessorFor` supplies
 * the chain state seq needs
 */
export function acceptorMiddleware(options: AcceptorMiddlewareOptions = {}) {
  const {
    keyProvider = null,
    header = DEFAULT_RECEIPT_HEADER,
    predecessorFor,
    challengeFor,
    statusCode = 403,
    exemptPaths = [],
  } = options;
  const headerName = header.toLowerCase();

  return function asqavAcceptor(
    req: AcceptorRequest,
    res: AcceptorResponse,
    next: () => void,
  ): void {
    const path = req.path ?? req.url ?? "";
    if (exemptPaths.includes(path)) {
      next();
      return;
    }

    const refuse = (reason: string, rule: string | null): void => {
      res.status(statusCode).json({ error: "peer_receipt_refused", reason, rule });
    };

    const rawHeader = (req.headers ?? {})[headerName];
    const raw = Array.isArray(rawHeader) ? rawHeader[0] : rawHeader;
    if (typeof raw !== "string" || raw === "") {
      refuse("no peer receipt presented", "missing");
      return;
    }

    const receipt = decodeReceipt(raw);
    if (receipt === null) {
      refuse("peer receipt header is not a JSON object", "malformed");
      return;
    }

    const decision = checkPeerReceipt(receipt, {
      keyProvider,
      predecessor: predecessorFor ? predecessorFor(receipt) : null,
      challenge: challengeFor ? challengeFor(receipt) : null,
    });
    if (!decision.accepted) {
      refuse(decision.reason, decision.rule);
      return;
    }

    if (res.locals) res.locals.asqavAcceptorDecision = decision;
    next();
  };
}
