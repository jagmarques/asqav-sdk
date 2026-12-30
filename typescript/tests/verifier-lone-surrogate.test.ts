// TextEncoder writes U+FFFD for a lone surrogate, so changed text could keep
// the signed bytes. The verifier and its byte functions refuse such text
import { generateKeyPairSync, sign } from "node:crypto";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { computeCounterpartyBinding } from "../src/counterparty.js";
import { verifyReceiptOffline } from "../src/index.js";
import { asqavJcs, asqavJcsPreCutover, jcs, jcsRfc8785 } from "../src/verifier/canonical.js";

type Obj = Record<string, any>;
const DIR = resolve(__dirname, "../../verifier/conformance-vectors/asqav-01-genesis-permit");
const load = (name: string): Obj => JSON.parse(readFileSync(resolve(DIR, name), "utf-8")) as Obj;

const HIGH = "a\ud800b";
const LOW = "a\udc00b";
const SWAPPED = "\udc00\ud800";
const PAIR = "\ud83d\ude00";
const asSigned = (text: string): string => text.replace(/[\ud800\udc00]/g, "\ufffd");

/** The genesis vector with extra payload members, signed by a fresh key */
function signed(extra: Obj): { doc: Obj; jwks: Obj } {
  const { publicKey, privateKey } = generateKeyPairSync("ed25519");
  const doc = load("receipt.json");
  const jwks = load("jwks.json");
  Object.assign(doc.payload, extra);
  const raw = publicKey.export({ format: "der", type: "spki" }).subarray(-32);
  for (const key of jwks.keys) key.public_key = raw.toString("base64");
  doc.signature.sig = sign(null, asqavJcs(doc.payload), privateKey).toString("base64");
  return { doc, jwks };
}

describe("a receipt with a lone surrogate is never verified", () => {
  it.each([HIGH, LOW, SWAPPED])("as a value: %j", (text) => {
    const { doc, jwks } = signed({ action_ref: asSigned(text) });
    expect(verifyReceiptOffline(doc, jwks).verdict).toBe("verified");
    doc.payload.action_ref = text;
    for (const input of [doc, JSON.stringify(doc)]) {
      const result = verifyReceiptOffline(input, jwks);
      expect(result.verdict).toBe("unverified");
      expect(result.axes[0].note).toContain("lone surrogate");
    }
  });

  it.each([HIGH, LOW])("as a member name inside a list: %j", (text) => {
    const { doc, jwks } = signed({ note: [[{ [asSigned(text)]: 1 }]] });
    expect(verifyReceiptOffline(doc, jwks).verdict).toBe("verified");
    doc.payload.note = [[{ [text]: 1 }]];
    expect(verifyReceiptOffline(doc, jwks).verdict).toBe("unverified");
  });

  it("nor with one in the predecessor", () => {
    // NEGCTL: a full pair is verified, also beside a self-holding envelope
    const whole = signed({ action_ref: PAIR, [PAIR]: 1 });
    const loop: Obj = {};
    loop.self = loop;
    expect(verifyReceiptOffline(whole.doc, whole.jwks).verdict).toBe("verified");
    expect(verifyReceiptOffline(whole.doc, whole.jwks, null, loop).verdict).toBe("verified");
    const { doc, jwks } = signed({});
    const other = signed({}).doc;
    other.payload.note = HIGH;
    const result = verifyReceiptOffline(doc, jwks, other);
    expect(result.verdict).toBe("unverified");
    expect(result.axes[0].note).toContain("lone surrogate");
  });

  it.each([HIGH, LOW])("nor with one in the originating envelope it binds: %j", (text) => {
    const origin = signed({ note: asSigned(text) }).doc;
    const { doc, jwks } = signed({ counterparty_binding: computeCounterpartyBinding(origin, { receiptRef: "act_abc" }) });
    expect(verifyReceiptOffline(doc, jwks, null, origin).verdict).toBe("verified");
    origin.payload.note = text;
    const result = verifyReceiptOffline(doc, jwks, null, origin);
    expect(result.verdict).toBe("unverified");
    expect(result.axes.find((a) => a.axis === "counterparty")!.note).toContain("unresolved");
  });
});

describe.each(Object.entries({ asqavJcs, asqavJcsPreCutover, jcs, jcsRfc8785 }))("%s", (_name, bytes) => {
  it("throws on a lone surrogate and writes a full pair", () => {
    for (const text of [HIGH, LOW, SWAPPED]) {
      expect(() => bytes(text)).toThrow("lone surrogate");
      expect(() => bytes([{ [text]: 1 }])).toThrow("lone surrogate");
    }
    expect(Buffer.from(bytes({ [PAIR]: PAIR })).toString("utf-8")).toBe(JSON.stringify({ [PAIR]: PAIR }));
  });
});
