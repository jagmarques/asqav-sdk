/**
 * Canonicalization shared across format adapters, a byte-for-byte port of the
 * Python oracle's `canonical.py`: `jcs`, `jcsRfc8785` and `asqavJcs` differ on
 * key order, NFC and numbers
 */

type JsonValue =
  | null
  | boolean
  | number
  | string
  | JsonValue[]
  | { [key: string]: JsonValue };

/**
 * A JSON number written as a FLOAT literal, kept so `500.0` re-emits as `500.0`
 * rather than the `500` JSON.parse collapses it to; the jcs dialects sign
 * numbers as the producer emitted them. The source lexeme rides along so the
 * profile range judges digits, never the parsed double
 */
export class RawFloat {
  constructor(public readonly value: number, public readonly lexeme?: string) {}

  // JSON.stringify re-emits the number itself, never the wrapper shape.
  toJSON(): number {
    return this.value;
  }
}

function isRawFloat(v: unknown): v is RawFloat {
  return v instanceof RawFloat;
}

/** A RawFloat the parser could make: numeric value, string or no lexeme, no
 *  other own key. Anything else is a container, not a leaf */
export function isRawFloatLeaf(v: unknown): v is RawFloat {
  if (!(v instanceof RawFloat)) return false;
  if (typeof v.value !== "number") return false;
  if (v.lexeme !== undefined && typeof v.lexeme !== "string") return false;
  return Reflect.ownKeys(v).every((k) => k === "value" || k === "lexeme");
}

/** True when `obj` nests deeper than `maxDepth`, on an explicit stack. A parser
 *  RawFloat is a leaf as in Python. Shared by both depth caps */
export function exceedsDepth(obj: unknown, maxDepth: number): boolean {
  const stack: Array<[unknown, number]> = [[obj, 0]];
  while (stack.length > 0) {
    const [cur, depth] = stack.pop() as [unknown, number];
    if (depth > maxDepth) return true;
    if (isRawFloatLeaf(cur)) continue;
    if (Array.isArray(cur)) {
      for (const v of cur) stack.push([v, depth + 1]);
    } else if (cur !== null && typeof cur === "object") {
      for (const v of Object.values(cur as Record<string, unknown>)) stack.push([v, depth + 1]);
    }
  }
  return false;
}

/**
 * An integer beyond IEEE-754 safe range, kept as exact source
 * digits. Collapsing it to the nearest double would let two distinct integers
 * share one signature and a tampered receipt verify
 */
/**
 * Largest integer magnitude both SDKs canonicalise identically. 2**53 is
 * exactly representable and both emit the same digits for it; 2**53 + 1 has no
 * exact double and JavaScript rounds it. Deliberately ONE ABOVE
 * Number.isSafeInteger: the upstream interop vector `number_2_to_53` pins 2**53
 * as canonical. The bound also excludes every integer at or above 1e21, where
 * toString switches to exponential notation and Python's str does not
 */
export const MAX_CANONICAL_INTEGER = 9007199254740992;

/** The same bound as an exact integer, for comparing against source digits. */
const MAX_CANONICAL_INTEGER_EXACT = 9007199254740992n;

/** Largest integer magnitude the Asqav profile admits (draft Section 4). */
export const MAX_PROFILE_INTEGER = 9007199254740991;

/**
 * A digest-covered integer with no exact double. JavaScript rounds it and
 * Python does not, so the same receipt canonicalises two ways and its signature
 * verifies in one SDK and fails in the other. Refusing it is what keeps a
 * verdict meaningful
 */
export class UnsafeIntegerError extends SyntaxError {
  constructor(message: string) {
    super(message);
    this.name = "UnsafeIntegerError";
  }
}

/** Integer the Asqav profile refuses: exactly representable yet out of range */
export class ProfileIntegerError extends SyntaxError {
  constructor(message: string) {
    super(message);
    this.name = "ProfileIntegerError";
  }
}

/** Assign a decoded member so `__proto__` stays own, never a prototype */
export function setMember(out: Record<string, unknown>, k: string, v: unknown): void {
  Object.defineProperty(out, k, { value: v, enumerable: true, writable: true, configurable: true });
}

/** JSON text in sorted member order, for local agreement and log hashes */
export function sortedJson(value: unknown): string {
  return JSON.stringify(sortDeep(value));
}

function sortDeep(value: unknown): unknown {
  if (Array.isArray(value)) return value.map(sortDeep);
  if (value !== null && typeof value === "object") {
    const out: Record<string, unknown> = {};
    for (const k of Object.keys(value).sort()) {
      setMember(out, k, sortDeep((value as Record<string, unknown>)[k]));
    }
    return out;
  }
  return value;
}

/**
 * A JSON object repeated a member name. Last-wins would hash
 * the bytes an attacker kept, so the strict parser throws before any hashing,
 * canonicalisation or signature check
 */
export class DuplicateMemberError extends SyntaxError {
  constructor(message: string) {
    super(message);
    this.name = "DuplicateMemberError";
  }
}

// Python repr(float): exponent form from 1e16 and below 1e-4, -0.0 kept
// Same shortest digits as JavaScript, laid out as 1e-07 and 7.6e+16
export function pythonFloatRepr(n: number): string {
  if (n === 0) return Object.is(n, -0) ? "-0.0" : "0.0";
  const [mantissa, exponent] = Math.abs(n).toExponential().split("e");
  const digits = mantissa.replace(".", "");
  const exp10 = Number(exponent);
  const sign = n < 0 ? "-" : "";
  if (exp10 >= 16 || exp10 < -4) return sign + exponentLayout(digits, exp10);
  return sign + positionalLayout(digits, exp10 + 1);
}

/** A plain fraction or a value past 2**53 came from a float lexeme (strict
 *  ingest refuses such integers), so Python writes it with repr */
export function writesAsFloat(n: number): boolean {
  return !Number.isInteger(n) || Math.abs(n) > MAX_CANONICAL_INTEGER;
}

function floatToString(n: number): string {
  if (!Number.isFinite(n)) {
    throw new Error(`non-finite number not allowed in JCS: ${n}`);
  }
  return pythonFloatRepr(n);
}

function exponentLayout(digits: string, exp10: number): string {
  const head = digits.length > 1 ? `${digits[0]}.${digits.slice(1)}` : digits;
  return `${head}e${exp10 < 0 ? "-" : "+"}${String(Math.abs(exp10)).padStart(2, "0")}`;
}

// point counts the digits left of the decimal point, 0 or less when none
function positionalLayout(digits: string, point: number): string {
  if (point <= 0) return `0.${"0".repeat(-point)}${digits}`;
  if (point >= digits.length) return `${digits}${"0".repeat(point - digits.length)}.0`;
  return `${digits.slice(0, point)}.${digits.slice(point)}`;
}

const PRESERVED = new WeakSet<object>();

/** True for an object or array the float-preserving parser built, where a
 *  plain -0 can only be the integer lexeme -0 */
export function isPreservedContainer(value: object): boolean {
  return PRESERVED.has(value);
}

/**
 * Parse JSON preserving float literals as `RawFloat`, mirroring Python's
 * `json.load`. Strict on two counts: a duplicated member at any depth throws,
 * and so does an integer outside +/-2**53, which no two readers canonicalise
 * alike
 */
export function parseJsonPreservingFloats(text: string): unknown {
  let i = 0;
  const ws = () => {
    while (i < text.length && (text[i] === " " || text[i] === "\t" || text[i] === "\n" || text[i] === "\r")) i++;
  };
  const err = (m: string): never => {
    throw new SyntaxError(`${m} at position ${i}`);
  };
  let depth = 0;
  const value = (): unknown => {
    ws();
    const c = text[i];
    if (c === "{" || c === "[") {
      if (++depth > 1000) err("maximum nesting depth exceeded");
      const v = c === "{" ? object() : array();
      PRESERVED.add(v);
      depth--;
      return v;
    }
    if (c === '"') return str();
    if (c === "-" || (c >= "0" && c <= "9")) return num();
    if (text.startsWith("true", i)) return (i += 4), true;
    if (text.startsWith("false", i)) return (i += 5), false;
    if (text.startsWith("null", i)) return (i += 4), null;
    return err(`unexpected token ${c ?? "EOF"}`);
  };
  const object = (): Record<string, unknown> => {
    const out: Record<string, unknown> = {};
    // Strict ingest (419): a repeated member name at any depth is terminal.
    const seen = new Set<string>();
    i++; // {
    ws();
    if (text[i] === "}") return i++, out;
    for (;;) {
      ws();
      if (text[i] !== '"') err("expected object key");
      const k = str();
      if (seen.has(k)) {
        throw new DuplicateMemberError(
          `duplicate JSON member name: ${JSON.stringify(k)} at position ${i}`,
        );
      }
      seen.add(k);
      ws();
      if (text[i++] !== ":") err("expected ':'");
      setMember(out, k, value());
      ws();
      const ch = text[i++];
      if (ch === "}") return out;
      if (ch !== ",") err("expected ',' or '}'");
    }
  };
  const array = (): unknown[] => {
    const out: unknown[] = [];
    i++; // [
    ws();
    if (text[i] === "]") return i++, out;
    for (;;) {
      out.push(value());
      ws();
      const ch = text[i++];
      if (ch === "]") return out;
      if (ch !== ",") err("expected ',' or ']'");
    }
  };
  const str = (): string => {
    const start = i;
    i++; // opening quote
    while (i < text.length) {
      const c = text[i];
      if (c === '"') {
        i++;
        return JSON.parse(text.slice(start, i)) as string; // reuse the engine for escape handling
      }
      if (c === "\\") i += 2;
      else i++;
    }
    return err("unterminated string");
  };
  const digit = (): boolean => text[i] >= "0" && text[i] <= "9";
  const digits = (): void => {
    while (i < text.length && digit()) i++;
  };
  const num = (): RawFloat | number => {
    // Strict RFC 8259 number grammar, matching Python json.loads (no leading
    // zero, a digit required after '.' and after the exponent marker, no bare
    // '-')
    const start = i;
    if (text[i] === "-") i++;
    if (text[i] === "0") i++;
    else if (text[i] >= "1" && text[i] <= "9") {
      i++;
      digits();
    } else err("invalid number");
    let isFloat = false;
    if (text[i] === ".") {
      isFloat = true;
      i++;
      if (!digit()) err("digit expected after decimal point");
      digits();
    }
    if (text[i] === "e" || text[i] === "E") {
      isFloat = true;
      i++;
      if (text[i] === "+" || text[i] === "-") i++;
      if (!digit()) err("digit expected in exponent");
      digits();
    }
    const lexeme = text.slice(start, i);
    const parsed = Number(lexeme);
    if (isFloat) return new RawFloat(parsed, lexeme);
    // Test the SOURCE DIGITS, never the parsed double:
    // Number("9007199254740993") is already 9007199254740992, so a magnitude
    // check on `parsed` would wave through the exact value this rule exists to
    // refuse
    const exact = BigInt(lexeme);
    if (exact > MAX_CANONICAL_INTEGER_EXACT || exact < -MAX_CANONICAL_INTEGER_EXACT) {
      throw new UnsafeIntegerError(
        `integer outside the canonical integer range +/-2**53: ${lexeme}; serialise it as ` +
          `a JSON string or an integer-rational pair`,
      );
    }
    return parsed;
  };
  const result = value();
  ws();
  if (i !== text.length) err("trailing content after JSON value");
  return result;
}

/**
 * Strip the `RawFloat` wrapper back to the exact shape `JSON.parse`
 * produces. Canonicalising callers keep the wrappers; callers needing the plain
 * wire shape unwrap them
 */
export function unwrapPreservedFloats(value: unknown): unknown {
  if (isRawFloat(value)) return value.value;
  if (Array.isArray(value)) return value.map(unwrapPreservedFloats);
  if (value !== null && typeof value === "object") {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      setMember(out, k, unwrapPreservedFloats(v));
    }
    return out;
  }
  return value;
}

/**
 * Strict ingest with `JSON.parse`-compatible values: a
 * duplicated member name at any depth throws. Replaces `JSON.parse` wherever
 * the float-preserving dialects are not needed
 */
export function parseJsonStrict(text: string): unknown {
  return unwrapPreservedFloats(parseJsonPreservingFloats(text));
}

/** First profile-range violation note, else null; `RawFloat` unwrapped first */
export function profileRangeNote(value: unknown): string | null {
  const stack: Array<[unknown, string]> = [[value, "$"]];
  while (stack.length > 0) {
    const [node, path] = stack.pop() as [unknown, string];
    if (isRawFloat(node)) {
      // Judge the SOURCE DIGITS, never the parsed double: an integer-valued
      // float lexeme binds digits the profile never validated as an integer
      if (
        node.lexeme !== undefined &&
        !/^-?\d+$/.test(node.lexeme) &&
        Number.isInteger(node.value) &&
        Math.abs(node.value) <= MAX_PROFILE_INTEGER
      ) {
        return `Asqav profile range +/-(2**53 - 1) excludes non-integer lexeme ${node.lexeme} at ${path}`;
      }
    }
    const v = isRawFloat(node) ? node.value : node;
    if (typeof v === "number") {
      if (Number.isInteger(v) && Math.abs(v) > MAX_PROFILE_INTEGER) {
        return `Asqav profile range +/-(2**53 - 1) excludes number ${v} at ${path}`;
      }
      continue;
    }
    if (Array.isArray(v)) {
      v.forEach((item, i) => stack.push([item, `${path}[${i}]`]));
    } else if (v !== null && typeof v === "object") {
      for (const [k, item] of Object.entries(v as Record<string, unknown>)) {
        stack.push([item, `${path}.${k}`]);
      }
    }
  }
  return null;
}

/** First plain `-0` path in a parsed value, else null. JSON.parse reads `-0`
 *  and `-0.0` alike though they sign differently; only raw text can say */
export function parsedNegativeZeroPath(value: unknown): string | null {
  const stack: Array<[unknown, string, number]> = [[value, "$", 0]];
  while (stack.length > 0) {
    const [node, path, depth] = stack.pop() as [unknown, string, number];
    if (Object.is(node, -0)) return path;
    // Past the nesting cap the core refuses the receipt as too deep anyway
    if (depth > 201 || node === null || typeof node !== "object" || isRawFloat(node)) continue;
    const entries = Array.isArray(node)
      ? node.map((item, i): [string, unknown] => [`[${i}]`, item])
      : Object.entries(node as Record<string, unknown>).map(([k, item]): [string, unknown] => [`.${k}`, item]);
    // A preserved container's plain -0 was the integer -0, Python's 0
    const keep = PRESERVED.has(node) ? entries.filter(([, item]) => !Object.is(item, -0)) : entries;
    for (const [step, item] of keep) stack.push([item, path + step, depth + 1]);
  }
  return null;
}

/** Throw `ProfileIntegerError` when parsed values leave the profile range */
export function assertProfileIntegers(value: unknown): void {
  const note = profileRangeNote(value);
  if (note !== null) throw new ProfileIntegerError(note);
}

/** Strict ingest plus the narrower profile range; shared parser unchanged */
export function parseProfileJson(text: string): unknown {
  const parsed = parseJsonPreservingFloats(text);
  assertProfileIntegers(parsed);
  return parsed;
}

// True for numeric v selecting the current profile (1 and 1.0, never true)
export function isCurrentProfileVersion(value: unknown): boolean {
  const v = isRawFloat(value) ? value.value : value;
  if (typeof v === "boolean") return false;
  return v === 1;
}

/** Recursively NFC-normalise every string key and value (mirrors `_nfc`). */
function nfc(obj: unknown): unknown {
  if (typeof obj === "string") return obj.normalize("NFC");
  if (isRawFloat(obj)) return obj;
  if (Array.isArray(obj)) return obj.map(nfc);
  if (obj !== null && typeof obj === "object") {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(obj as Record<string, unknown>)) {
      setMember(out, (k as string).normalize("NFC"), nfc(v));
    }
    return out;
  }
  return obj;
}

/**
 * Compare two strings by Unicode CODE POINT (Python `sort_keys` ordering). JS
 * string `<` compares by UTF-16 code unit, which differs from code point on
 * supplementary-plane characters
 */
export function compareCodePoints(a: string, b: string): number {
  const ai = a[Symbol.iterator]();
  const bi = b[Symbol.iterator]();
  for (;;) {
    const an = ai.next();
    const bn = bi.next();
    if (an.done && bn.done) return 0;
    if (an.done) return -1;
    if (bn.done) return 1;
    const ac = an.value.codePointAt(0)!;
    const bc = bn.value.codePointAt(0)!;
    if (ac !== bc) return ac < bc ? -1 : 1;
  }
}

/**
 * JSON string serialization matching Python `json.dumps(ensure_ascii=False)`:
 * short-escapes the five C0 shorthands, other control chars as \u00xx,
 * everything else verbatim. `/` is not escaped
 */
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

/** ECMAScript Number.prototype.toString form (RFC 8785 number rule). */
function numberToString(n: number): string {
  if (!Number.isFinite(n)) {
    throw new Error(`non-finite number not allowed in JCS: ${n}`);
  }
  // Map -0 to "0", as both Python json.dumps and ECMAScript do for the corpus.
  if (n === 0) return "0";
  // V8's Number.toString is already the ECMAScript shortest round-trip form,
  // which is exactly the RFC 8785 number serialisation (verified byte-equal).
  return n.toString();
}

/**
 * Serialise with a chosen key-comparison function. `honorFloat` picks the
 * number dialect: true emits the float form `500.0`, false collapses a
 * whole-valued float to `500` (strict RFC 8785)
 */
function serialize(
  value: unknown,
  keyCompare: (a: string, b: string) => number,
  honorFloat: boolean,
): string {
  if (value === null) return "null";
  if (value === true) return "true";
  if (value === false) return "false";
  if (isRawFloat(value)) return honorFloat ? floatToString(value.value) : numberToString(value.value);
  if (typeof value === "number") {
    return honorFloat && writesAsFloat(value) ? floatToString(value) : numberToString(value);
  }
  if (typeof value === "string") return jsonString(value);
  if (Array.isArray(value)) {
    return "[" + value.map((v) => serialize(v, keyCompare, honorFloat)).join(",") + "]";
  }
  if (typeof value === "object") {
    const obj = value as Record<string, unknown>;
    const keys = Object.keys(obj).sort(keyCompare);
    const parts: string[] = [];
    for (const k of keys) {
      parts.push(jsonString(k) + ":" + serialize(obj[k], keyCompare, honorFloat));
    }
    return "{" + parts.join(",") + "}";
  }
  throw new TypeError(`unserialisable type in JCS input: ${typeof value}`);
}

const LONE_SURROGATE_RE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/;

/** True when a string, member name or nested value has a lone surrogate. */
export function hasLoneSurrogate(value: unknown): boolean {
  const seen = new Set<object>();
  const stack: unknown[] = [value];
  while (stack.length > 0) {
    const node = stack.pop();
    if (typeof node === "string") {
      if (LONE_SURROGATE_RE.test(node)) return true;
    } else if (node !== null && typeof node === "object" && !ArrayBuffer.isView(node) && !seen.has(node)) {
      seen.add(node);
      for (const [name, item] of Object.entries(node)) stack.push(name, item);
    }
  }
  return false;
}

/** UTF-8 bytes. TextEncoder writes U+FFFD for a lone surrogate, so two texts
 *  would share one signature; throw as Python does */
export function utf8Bytes(text: string): Uint8Array {
  if (LONE_SURROGATE_RE.test(text)) {
    throw new TypeError("lone surrogate not allowed in text to hash or sign: it has no UTF-8 form");
  }
  return new TextEncoder().encode(text);
}

const utf16CompareKeys = (a: string, b: string): number => (a < b ? -1 : a > b ? 1 : 0);

/** AERF/ACTA-dialect JCS: NFC, code-point key sort, floats as Python repr */
export function jcs(obj: unknown): Uint8Array {
  return utf8Bytes(serialize(nfc(obj), compareCodePoints, true));
}

/** Asqav cloud JCS bytes, byte-identical to the cloud signer: no NFC, Python
 *  float repr, member names in UTF-16 code-unit order (JS string compare) */
export function asqavJcs(obj: unknown): Uint8Array {
  return utf8Bytes(serialize(obj, utf16CompareKeys, true));
}

/**
 * Instant from which the issuing platform emits RFC 8785 member order on the
 * wire. Pinned to the production deploy of the emitter change; receipts issued
 * later never get the pre-cutover retry
 */
export const JCS_UTF16_CUTOVER = "2026-09-02T18:05:09+00:00";

/**
 * The code-point member order the cloud emitted before
 * JCS_UTF16_CUTOVER. Diagnostic only: a signature that verifies solely under
 * these bytes is reported as the pre-cutover dialect, never as verified
 */
export function asqavJcsPreCutover(obj: unknown): Uint8Array {
  return utf8Bytes(serialize(obj, compareCodePoints, true));
}

// True when any object member name, at any depth, carries a character above
// U+FFFF. A lone surrogate encodes no such character, so only a full surrogate
// pair counts (mirrors Python)
export function hasSupplementaryMemberName(obj: unknown): boolean {
  const stack: unknown[] = [obj];
  while (stack.length > 0) {
    const node = stack.pop();
    if (Array.isArray(node)) {
      for (const v of node) stack.push(v);
    } else if (node !== null && typeof node === "object") {
      for (const [k, v] of Object.entries(node as Record<string, unknown>)) {
        if (/[\uD800-\uDBFF][\uDC00-\uDFFF]/.test(k)) return true;
        stack.push(v);
      }
    }
  }
  return false;
}

/**
 * Strict RFC 8785 JCS bytes (UTF-16 code-unit key sort, ECMAScript numbers)
 * with NFC
 */
export function jcsRfc8785(obj: unknown): Uint8Array {
  return utf8Bytes(serialize(nfc(obj), utf16CompareKeys, false));
}

export type { JsonValue };
