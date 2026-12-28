/** JCS bytes the cloud signs and the chain hashes over; canonicalize.ts
 *  writes small fractions differently */

import { isRawFloatLeaf, pythonFloatRepr, utf8Bytes, writesAsFloat } from "./verifier/canonical.js";

type JsonValue =
  | null
  | boolean
  | number
  | string
  | JsonValue[]
  | { [key: string]: JsonValue };

/**
 * Canonicalize a JSON-serializable value to JCS bytes. Throws TypeError for
 * values JSON cannot represent (functions, undefined, BigInt, Symbol), for
 * non-finite numbers and for a lone surrogate, which has no UTF-8 form
 */
export function canonicalJson(value: unknown): Uint8Array {
  return utf8Bytes(canonicalString(value));
}

/** String(value) that never throws, also for an object without a prototype. */
export function safeString(value: unknown): string {
  try {
    return String(value);
  } catch {
    return Object.prototype.toString.call(value);
  }
}

/** JSON-safe projection so digests never throw on host objects. */
export function toJsonSafeResult(value: unknown): unknown {
  if (value === undefined) return undefined;
  try {
    const roundTripped: unknown = JSON.parse(JSON.stringify(value) ?? "null");
    return roundTripped === undefined ? safeString(value) : roundTripped;
  } catch {
    return safeString(value);
  }
}

/** Preview stringify that never throws on BigInt or circular values. */
export function safeStringify(value: unknown): string {
  if (typeof value === "string") return value;
  try {
    return JSON.stringify(value) ?? safeString(value);
  } catch {
    return safeString(value);
  }
}

function canonicalString(value: unknown): string {
  if (value === null) return "null";
  if (value === true) return "true";
  if (value === false) return "false";
  if (isRawFloatLeaf(value)) return floatLeafToCanonical(value.value);
  if (typeof value === "number") {
    if (!Number.isFinite(value)) {
      throw new TypeError("NaN / Infinity are not allowed in canonical JSON");
    }
    return numberToCanonical(value);
  }
  if (typeof value === "string") {
    return jsonString(value);
  }
  if (Array.isArray(value)) {
    return "[" + value.map(canonicalString).join(",") + "]";
  }
  if (typeof value === "object") {
    const obj = value as Record<string, unknown>;
    // Sort by UTF-16 code unit; JS default Array.prototype.sort on strings
    // already does this
    const keys = Object.keys(obj).sort();
    const parts: string[] = [];
    for (const k of keys) {
      parts.push(jsonString(k) + ":" + canonicalString(obj[k]));
    }
    return "{" + parts.join(",") + "}";
  }
  throw new TypeError(`Not JSON-serializable: ${typeof value}`);
}

/** Largest integer magnitude the Asqav profile admits (draft Section 4). */
export const MAX_PROFILE_INTEGER = 9007199254740991;

function numberToCanonical(n: number): string {
  // Map -0 to 0 so equal mathematical values produce identical bytes.
  if (n === 0) return "0";
  assertProfileRange(n);
  // A fraction came from a float: write Python repr (1e-07, not 1e-7)
  return writesAsFloat(n) ? pythonFloatRepr(n) : n.toString();
}

function assertProfileRange(n: number): void {
  // The profile ends at 2**53 - 1, so 2**53 is refused though it round-trips
  // (a rounded 2**53+1 looks identical)
  if (Number.isInteger(n) && Math.abs(n) > MAX_PROFILE_INTEGER) {
    throw new RangeError(
      `integer outside the Asqav profile range +/-(2**53 - 1): ${n}; serialise ` +
        `it as a JSON string or an integer-rational pair`,
    );
  }
}

/**
 * A float literal kept by the float-preserving parser. json.dumps writes
 * repr(float) for it, so follow that, not the JavaScript number form.
 */
function floatLeafToCanonical(n: number): string {
  if (!Number.isFinite(n)) {
    throw new TypeError("NaN / Infinity are not allowed in canonical JSON");
  }
  assertProfileRange(n);
  return pythonFloatRepr(n);
}

function jsonString(s: string): string {
  let out = '"';
  for (let i = 0; i < s.length; i++) {
    const code = s.charCodeAt(i);
    const ch = s[i];
    if (ch === '"') {
      out += '\\"';
    } else if (ch === "\\") {
      out += "\\\\";
    } else if (code === 0x08) {
      out += "\\b";
    } else if (code === 0x09) {
      out += "\\t";
    } else if (code === 0x0a) {
      out += "\\n";
    } else if (code === 0x0c) {
      out += "\\f";
    } else if (code === 0x0d) {
      out += "\\r";
    } else if (code < 0x20) {
      out += "\\u" + code.toString(16).padStart(4, "0");
    } else {
      out += ch;
    }
  }
  out += '"';
  return out;
}
