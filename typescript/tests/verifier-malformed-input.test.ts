import { existsSync, readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { describe, expect, it } from "vitest";
import SDK_CONSTANTS from "../../python/src/asqav/sdk_constants.json";
import { computeCounterpartyBinding, verifyCounterpartyBinding } from "../src/counterparty.js";
import { FIRST_RECEIPT_SEED, deriveChainHash, verifyChain, type ChainRecord } from "../src/replay.js";
import { RawFloat } from "../src/verifier/canonical.js";
import { verify } from "../src/verifier/core.js";
import { ADAPTERS } from "../src/verifier/index.js";
import { keyProviderFor, loadJson } from "../src/verifier/runner.js";

const VECTORS = resolve(__dirname, "../../verifier/conformance-vectors");
type Doc = Record<string, unknown>;
type Slot = "receipt" | "predecessor" | "envelope" | "keys";

const manifest = JSON.parse(readFileSync(join(VECTORS, "manifest.json"), "utf-8")) as { dir: string; format: string }[];

function inputs(name: string): Record<Slot, unknown> {
  const row = manifest.find((r) => r.dir.split("/").pop() === name);
  if (row === undefined) throw new Error(`no vector ${name}`);
  const dir = join(VECTORS, row.dir);
  const optional = (file: string) => (existsSync(join(dir, file)) ? loadJson(join(dir, file)) : null);
  return {
    receipt: loadJson(join(dir, "receipt.json")),
    predecessor: optional("predecessor.json"),
    envelope: optional("originating_envelope.json"),
    keys: keyProviderFor(dir, row.format),
  };
}

function verdictOf(i: Record<Slot, unknown>): string {
  return verify(i.receipt as Doc, ADAPTERS, i.keys as Doc, i.predecessor as Doc | null, {
    originatingEnvelope: i.envelope as Doc | null,
  }).verdict;
}

function put(doc: unknown, path: (string | number)[], value: unknown): void {
  let node = doc as Record<string | number, unknown>;
  for (const step of path.slice(0, -1)) node = node[step] as Record<string | number, unknown>;
  node[path[path.length - 1]] = value;
}

const ACTA = "acta-01-genesis";
const AERF = "aerf-01-genesis";
const AGENT = "agentreceipts-up-04-truncated-proof-value";
const PIPELOCK = "pipelock-ev2-01-proxy-decision";

describe("malformed receipts and keys end in a verdict", () => {
  it.each<[string, Slot, (string | number)[], unknown]>([
    ["asqav-39-malformed-type", "keys", ["keys", 0, "status"], 1.5],
    ["asqav-39-malformed-type", "keys", ["keys", 0, "public_key"], "0"],
    ["asqav-41-hash-unrecognised-version", "receipt", ["v"], Infinity],
    ["aerf-up-05-impact-no-parent-sig", "receipt", ["pdp_key_id"], [[]]],
    [AERF, "receipt", ["key_id"], []],
    [AERF, "keys", [], 1.5],
    [ACTA, "receipt", ["payload", "issuer_id"], NaN],
    ["asqav-03-chain-link", "predecessor", ["payload", "extra"], NaN],
    [ACTA, "receipt", ["payload", "extra"], Infinity],
    [ACTA, "receipt", ["payload", "extra"], [Infinity]],
    [ACTA, "receipt", ["signature", "alg"], 1.5],
    [ACTA, "keys", ["keys"], "0"],
    [ACTA, "keys", ["keys"], true],
    [ACTA, "keys", ["keys"], [null]],
    [ACTA, "keys", [], "x"],
    [ACTA, "keys", ["keys", 0, "x"], "0"],
    [ACTA, "keys", ["keys", 0, "x"], 1.5],
    [ACTA, "keys", ["keys", 0, "x"], null],
    [PIPELOCK, "receipt", ["payload"], Infinity],
    [PIPELOCK, "receipt", ["payload_kind"], []],
    [PIPELOCK, "receipt", ["signature", "signer_key_id"], []],
    [PIPELOCK, "keys", [], "x"],
    [AGENT, "receipt", ["proof", "verificationMethod"], 1.5],
    [AGENT, "receipt", ["credentialSubject", "chain"], "x"],
    [AGENT, "receipt", ["credentialSubject", "chain"], -1],
    [AGENT, "keys", [], -1],
  ])("%s: %s %j = %j", (name, slot, path, value) => {
    const i = inputs(name);
    if (path.length === 0) i[slot] = value;
    else put(i[slot], path, value);
    let answer: string;
    try {
      answer = verdictOf(i);
    } catch (exc) {
      answer = String(exc);
    }
    expect(answer).toBe("unverified");
  });
});

describe("a hash-mode receipt with a member of a wrong type", () => {
  const structureOf = (i: Record<Slot, unknown>) => {
    const result = verify(i.receipt as Doc, ADAPTERS, i.keys as Doc);
    const axis = result.axes.find((a) => a.axis === "structure");
    return [axis?.result, axis?.note, result.verdict];
  };

  it.each<[string, unknown]>([
    ["hash_algo", 7],
    ["hash_algo", new RawFloat(1.5)],
    ["metadata", []],
    ["metadata", new RawFloat(1.5)],
  ])("names %s = %j", (member, value) => {
    const i = inputs("asqav-05-hash-mode-prod");
    // NEGCTL: the unchanged receipt passes the same structure check
    expect(structureOf(i)[0]).toBe("PASS");
    put(i.receipt, [member], value);
    const note = `hash-mode receipt members of a wrong type: ${member}`;
    expect(structureOf(i)).toEqual(["FAIL", note, "unverified"]);
  });

  it("routes a float payload as hash mode", () => {
    const i = inputs("asqav-05-hash-mode-prod");
    put(i.receipt, ["payload"], new RawFloat(1.5));
    const note = "hash-mode signature receipt; required flat fields present";
    expect(structureOf(i)).toEqual(["PASS", note, "unverified"]);
  });
});

const LONE = String.fromCharCode(0xd800);

describe("a chain record without a hash", () => {
  it.each([0, 1, 2])("record %i breaks itself and its successor", (broken) => {
    const records: ChainRecord[] = [];
    for (const i of [0, 1, 2]) {
      const envelope: Record<string, unknown> = { text: i === broken ? LONE : "x" };
      // The successor of the broken record names no predecessor at all
      if (i === 0) envelope.previousReceiptHash = FIRST_RECEIPT_SEED;
      else if (i !== broken + 1) envelope.previousReceiptHash = deriveChainHash(records[i - 1].signedEnvelope);
      records.push({ signedEnvelope: envelope });
    }
    let result: ReturnType<typeof verifyChain> | string;
    try {
      result = verifyChain(records);
    } catch (exc) {
      result = String(exc);
    }
    expect(result).toMatchObject({
      chainIntegrity: false,
      steps: [0, 1, 2].map((i) => ({ chainValid: i !== broken && i !== broken + 1 })),
    });
    const reason = `record ${broken} has no canonical form, so its hash and the link to it cannot be checked`;
    expect((result as ReturnType<typeof verifyChain>).steps.map((s) => s.error)).toEqual(
      [0, 1, 2].map((i) => (i === broken ? reason : undefined)),
    );
  });
});

describe("a binding over an acknowledgment with text its hash does not cover", () => {
  // NEGCTL: the same acknowledgment with whole text carries no note
  it.each([[LONE, true], ["x", false]])("%j", (text, noted) => {
    const origin = { payload: { action_id: "o" }, signature: { alg: "Ed25519", kid: "k", sig: "AA==" } };
    const ack = { payload: { counterparty_binding: computeCounterpartyBinding(origin), extra: [text] }, signature: { kid: "b" } };
    const result = verifyCounterpartyBinding(ack, origin);
    expect(result.label).toBe("matches");
    expect(result.note).toBe(noted ? SDK_CONSTANTS.UNCOVERED_TEXT_NOTE : undefined);
  });
});
