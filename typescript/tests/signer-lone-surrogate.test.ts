// TextEncoder writes U+FFFD for a lone surrogate, so two texts would share one
// digest. Every digest path of the signer refuses such text
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { canonicalize, canonicalizeToolArgs, hashAction } from "../src/canonicalize.js";
import {
  computeCounterpartyBinding, termsDigestOf, verifyCounterpartyBinding,
} from "../src/counterparty.js";
import { receiptDigest } from "../src/doors.js";
import { Agent, _resetForTests, digestResultValue, init } from "../src/index.js";
import { canonicalJson } from "../src/jcs.js";
import { FIRST_RECEIPT_SEED, deriveChainHash, verifyChain } from "../src/replay.js";

const LONE = ["a\ud800b", "a\udc00b"];
const REPLACED = "a\ufffdb";
const PAIR = "\ud83d\ude00";
const hex = (bytes: Uint8Array): string => Buffer.from(bytes).toString("hex");

const digests: Array<[string, (text: string) => string]> = [
  ["canonicalJson value", (t) => hex(canonicalJson({ note: t }))],
  ["canonicalJson member name", (t) => hex(canonicalJson([[{ [t]: 1 }]]))],
  ["canonicalize value", (t) => hex(canonicalize({ note: t }))],
  ["canonicalize member name", (t) => hex(canonicalize([[{ [t]: 1 }]]))],
  ["canonicalizeToolArgs", (t) => String(canonicalizeToolArgs({ note: t }))],
  ["termsDigestOf", (t) => termsDigestOf({ note: t })],
  ["receiptDigest", (t) => receiptDigest({ payload: { note: t } })],
  ["deriveChainHash", (t) => deriveChainHash({ payload: { note: t } })],
  ["digestResultValue text", (t) => digestResultValue(t)],
  ["digestResultValue object", (t) => digestResultValue({ note: t })],
];

describe("a digest refuses a lone surrogate", () => {
  it.each(digests)("%s", (_name, digest) => {
    for (const text of LONE) expect(() => digest(text)).toThrow("lone surrogate");
    expect(digest(PAIR)).not.toBe(digest(REPLACED));
  });
});

describe("a changed text does not keep a recorded digest", () => {
  it.each(LONE)("verifyChain: %j", (text) => {
    const payload = { note: REPLACED, previousReceiptHash: FIRST_RECEIPT_SEED };
    const chainHash = deriveChainHash(payload);
    expect(verifyChain([{ signedEnvelope: payload, chainHash }]).chainIntegrity).toBe(true);
    const changed = { ...payload, note: text };
    const broken = verifyChain([{ signedEnvelope: changed, chainHash }]);
    expect(broken.chainIntegrity).toBe(false);
    expect(broken.steps[0].error).toContain("no canonical form");
  });

  it.each(LONE)("verifyCounterpartyBinding: %j", (text) => {
    const origin = (note: string) => ({
      payload: { action_id: "act_abc", note },
      signature: { alg: "ml-dsa-65", kid: "kid-A", sig: "AAAA" },
    });
    const binding = computeCounterpartyBinding(origin(REPLACED), { terms: { note: REPLACED } });
    const ack = (terms: object) => ({
      payload: { counterparty_binding: { ...binding, terms } },
      signature: { alg: "ml-dsa-65", kid: "kid-B", sig: "BBBB" },
    });
    const same = verifyCounterpartyBinding(ack({ note: REPLACED }), origin(REPLACED));
    // NEGCTL: the unchanged text keeps its digest
    expect(same.envelopeHashMatches).toBe(true);
    const changedOrigin = verifyCounterpartyBinding(ack({ note: REPLACED }), origin(text));
    expect(changedOrigin).toMatchObject({ envelopeHashMatches: null, label: "unresolved" });
    const changedTerms = verifyCounterpartyBinding(ack({ note: text }), origin(REPLACED));
    expect(changedTerms).toMatchObject({ valid: false, label: "malformed" });
  });
});

describe("hash-only signing", () => {
  beforeEach(() => {
    vi.stubEnv("ASQAV_MODE", "");
    _resetForTests();
  });
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllEnvs();
    _resetForTests();
  });

  it("sends nothing for a text with a lone surrogate", async () => {
    const fetched = vi.spyOn(globalThis, "fetch").mockImplementation(async () =>
      Response.json({
        agent_id: "agt_fixture", name: "fixture", public_key: "fixture-public",
        key_id: "fixture-id", algorithm: "ml-dsa-65", capabilities: [],
        created_at: "2026-09-08", signature: "fixture-signature",
        signature_id: "sig_fixture", action_id: "act_fixture",
        timestamp: "2026-09-08", verification_url: "https://fixture.invalid",
      }));
    init({
      apiKey: "fixture-key-not-a-credential",
      baseUrl: "https://stub.invalid/api/v1",
      mode: "hash-only",
    });
    const agent = await Agent.create({ name: "fixture" });
    await agent.sign({ actionType: "api:call", context: { note: REPLACED } });
    const before = fetched.mock.calls.length;
    for (const text of LONE) {
      await expect(agent.sign({ actionType: "api:call", context: { note: text } }))
        .rejects.toThrow("lone surrogate");
      await expect(hashAction("api:call", { note: text })).rejects.toThrow("lone surrogate");
    }
    expect(fetched.mock.calls.length).toBe(before);
  });
});
