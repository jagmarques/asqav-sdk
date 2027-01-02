// Acceptor admission control (criterion 472, B15), TS half of test_acceptor.py
// Rules refuse receipts the VERIFIER accepts, so fixtures are minted

import { createHash, createPrivateKey, createPublicKey, sign as nodeSign } from "node:crypto";
import { readFileSync } from "node:fs";
import { join, resolve } from "node:path";
import { describe, expect, it } from "vitest";

import { acceptorMiddleware, checkPeerReceipt } from "../src/acceptor.js";
import { ADAPTERS } from "../src/verifier/index.js";
import { verify } from "../src/verifier/core.js";

const CORPUS = resolve(__dirname, "..", "..", "verifier", "conformance-vectors");

const SEED_PHRASE = "asqav conformance corpus v1 seq-continuity signing seed";
const KID = "asqav-seq-vec-key";
const ISSUER = "Asqav Ltd";
const ZERO_DIGEST = createHash("sha256").update("").digest("hex");

// The verifier verifies Ed25519 through node:crypto, so sign through it too
// with no second implementation in the fixtures
const PKCS8_ED25519_PREFIX = Buffer.from("302e020100300506032b657004220420", "hex");
const SPKI_ED25519_PREFIX = Buffer.from("302a300506032b6570032100", "hex");

function seed(): Buffer {
  return createHash("sha256").update(SEED_PHRASE, "utf-8").digest();
}

function privateKey() {
  return createPrivateKey({
    key: Buffer.concat([PKCS8_ED25519_PREFIX, seed()]),
    format: "der",
    type: "pkcs8",
  });
}

function rawPublicKey(): Buffer {
  const spki = createPublicKey(privateKey()).export({ format: "der", type: "spki" });
  return spki.subarray(SPKI_ED25519_PREFIX.length);
}

function jcs(obj: unknown): Buffer {
  // Matches the oracle's asqavJcs for flat ASCII payloads
  return Buffer.from(canonical(obj), "utf-8");
}

function canonical(value: unknown): string {
  if (value === null || typeof value !== "object") return JSON.stringify(value);
  if (Array.isArray(value)) return `[${value.map(canonical).join(",")}]`;
  const entries = Object.keys(value as Record<string, unknown>)
    .sort()
    .map((k) => `${JSON.stringify(k)}:${canonical((value as Record<string, unknown>)[k])}`);
  return `{${entries.join(",")}}`;
}

function signed(
  actionRef: string,
  previous: string,
  extra: Record<string, unknown> = {},
): Record<string, unknown> {
  const payload: Record<string, unknown> = {
    type: "protectmcp:decision",
    v: 1,
    mode: "payload",
    issued_at: "2026-08-30T12:00:00+00:00",
    issuer_id: ISSUER,
    agent_id: "agt_acceptor_001",
    action_ref: actionRef,
    payload_digest: { hash: ZERO_DIGEST, size: 0 },
    policy_digest: `sha256:${ZERO_DIGEST}`,
    previousReceiptHash: previous,
    decision: "allow",
    tool_name: "demo.action",
    ...extra,
  };
  const sig = nodeSign(null, jcs(payload), privateKey());
  return {
    payload,
    signature: { alg: "Ed25519", kid: KID, sig: Buffer.from(sig).toString("base64") },
    anchors: [],
  };
}

function signedJwks(): Record<string, unknown> {
  const pub = rawPublicKey();
  return {
    keys: [
      {
        kid: KID,
        issuer_id: ISSUER,
        alg: "Ed25519",
        status: "active",
        public_key: Buffer.from(pub).toString("base64"),
      },
    ],
  };
}

/** A predecessor and the successor that links to it, both properly signed. */
function chained(firstExtra: Record<string, unknown>, secondExtra: Record<string, unknown>) {
  const first = signed("act_1", "0".repeat(64), firstExtra);
  const link = createHash("sha256").update(jcs(first.payload)).digest("hex");
  const second = signed("act_2", link, secondExtra);
  return { receipt: second, jwks: signedJwks(), predecessor: first };
}

function vec(name: string) {
  const load = (f: string) =>
    JSON.parse(readFileSync(join(CORPUS, name, f), "utf-8")) as Record<string, unknown>;
  return { receipt: load("receipt.json"), jwks: load("jwks.json"), predecessor: load("predecessor.json") };
}

describe("acceptor: admits what verifies", () => {
  it("admits a clean peer receipt", () => {
    const { receipt, jwks, predecessor } = chained({ seq: 7 }, { seq: 8 });
    const got = checkPeerReceipt(receipt, { keyProvider: jwks, predecessor });
    expect(got.accepted, got.reason).toBe(true);
    expect(got.firstFailingEdge).toBeNull();
    expect(got.rule).toBeNull();
  });

  it("the fixture really does verify, so an admission is not a default", () => {
    const { receipt, jwks, predecessor } = chained({ seq: 7 }, { seq: 8 });
    const result = verify(receipt, ADAPTERS, jwks, predecessor);
    expect(["verified", "verified_keyed"]).toContain(result.verdict);
  });
});

describe("acceptor: refuses what does not verify", () => {
  it("refuses a withheld-receipt gap and names the seq edge", () => {
    const { receipt, jwks, predecessor } = vec("asqav-18-seq-gap");
    const got = checkPeerReceipt(receipt, { keyProvider: jwks, predecessor });
    expect(got.accepted).toBe(false);
    expect(got.firstFailingEdge).toBe("seq");
    expect(got.rule).toBe("verifier");
  });

  it("refuses a substituted key though the signature verifies", () => {
    const receipt = JSON.parse(
      readFileSync(join(CORPUS, "asqav-22-key-substituted", "receipt.json"), "utf-8"),
    ) as Record<string, unknown>;
    const jwks = JSON.parse(
      readFileSync(join(CORPUS, "asqav-22-key-substituted", "jwks.json"), "utf-8"),
    ) as Record<string, unknown>;
    const got = checkPeerReceipt(receipt, { keyProvider: jwks });
    expect(got.accepted).toBe(false);
    expect(got.firstFailingEdge).toBe("key_binding");
    expect(got.failureClass).toBe("invalid");
  });
});

describe("acceptor: expiry is an acceptor rule, not a verdict", () => {
  const expiring = (when: Date) =>
    chained({ seq: 7 }, { seq: 8, expires_at: when.toISOString() });

  it("the verifier still calls an expired receipt verified", () => {
    // The rule's premise, asserted rather than assumed
    const { receipt, jwks, predecessor } = expiring(new Date(Date.now() - 86_400_000));
    const result = verify(receipt, ADAPTERS, jwks, predecessor);
    const expiry = result.axes.find((a) => a.axis === "expiry");
    expect(expiry, "no expiry axis; the premise no longer holds").toBeDefined();
    expect(expiry!.result).toBe("FAIL");
    expect(["verified", "verified_keyed"]).toContain(result.verdict);
  });

  it("refuses an expired receipt", () => {
    const { receipt, jwks, predecessor } = expiring(new Date(Date.now() - 86_400_000));
    const got = checkPeerReceipt(receipt, { keyProvider: jwks, predecessor });
    expect(got.accepted).toBe(false);
    expect(got.rule).toBe("expiry");
  });

  it("admits an unexpired receipt", () => {
    // Control: without it the rule could refuse everything and pass
    const { receipt, jwks, predecessor } = expiring(new Date(Date.now() + 86_400_000));
    const got = checkPeerReceipt(receipt, { keyProvider: jwks, predecessor });
    expect(got.accepted, got.reason).toBe(true);
  });

  it("honours the caller-supplied clock", () => {
    const stamp = new Date("2026-10-01T00:00:00Z");
    const { receipt, jwks, predecessor } = expiring(stamp);
    const before = checkPeerReceipt(receipt, {
      keyProvider: jwks,
      predecessor,
      now: new Date(stamp.getTime() - 86_400_000),
    });
    const after = checkPeerReceipt(receipt, {
      keyProvider: jwks,
      predecessor,
      now: new Date(stamp.getTime() + 86_400_000),
    });
    expect(before.accepted, before.reason).toBe(true);
    expect(after.accepted).toBe(false);
    expect(after.rule).toBe("expiry");
  });

  it("judges the expiry axis on the caller's clock", () => {
    const issued = "2019-12-31T00:00:00Z";
    const { receipt, jwks, predecessor } = chained(
      { seq: 7, issued_at: issued },
      { seq: 8, issued_at: issued, expires_at: "2020-01-02T00:00:00Z" },
    );
    const at = (day: string) =>
      checkPeerReceipt(receipt, { keyProvider: jwks, predecessor, now: new Date(day) });
    const inside = at("2020-01-01T00:00:00Z");
    expect(inside.accepted, inside.reason).toBe(true);
    expect(at("2020-01-03T00:00:00Z").rule).toBe("expiry");
  });

  it("judges a W3C validity window on the caller's clock", () => {
    const load = (f: string) =>
      JSON.parse(
        readFileSync(join(CORPUS, "w3c-vc-01-didweb-happy-path", f), "utf-8"),
      ) as Record<string, unknown>;
    const receipt = load("receipt.json");
    const keyProvider = load("did_map.json");
    const until = Date.parse("2027-08-01T00:00:00Z");
    const at = (ms: number) => checkPeerReceipt(receipt, { keyProvider, now: new Date(ms) });
    const inside = at(until - 1000);
    expect(inside.accepted, inside.reason).toBe(true);
    const past = at(until + 1000);
    expect(past.accepted).toBe(false);
    expect(past.rule).toBe("expiry");
  });

  it("refuses an unreadable expiry rather than reading it as no expiry", () => {
    const { receipt, jwks, predecessor } = chained(
      { seq: 7 },
      { seq: 8, expires_at: "not-a-timestamp" },
    );
    const got = checkPeerReceipt(receipt, { keyProvider: jwks, predecessor });
    expect(got.accepted).toBe(false);
    expect(got.rule).toBe("expiry");
  });
});

describe("acceptor: seq downgrade", () => {
  it("refuses a peer that carried a counter and stops", () => {
    const { receipt, jwks, predecessor } = chained({ seq: 7 }, {});
    const got = checkPeerReceipt(receipt, { keyProvider: jwks, predecessor });
    expect(got.accepted).toBe(false);
    expect(got.rule).toBe("seq_downgrade");
  });

  it("still admits a peer that never carried one", () => {
    // Absence stays legal, or every receipt minted before the counter shipped
    // would be refused
    const { receipt, jwks, predecessor } = chained({}, {});
    const got = checkPeerReceipt(receipt, { keyProvider: jwks, predecessor });
    expect(got.accepted, got.reason).toBe(true);
  });

  it("admits a contiguous pair", () => {
    const { receipt, jwks, predecessor } = chained({ seq: 7 }, { seq: 8 });
    const got = checkPeerReceipt(receipt, { keyProvider: jwks, predecessor });
    expect(got.accepted, got.reason).toBe(true);
  });

  it("does not invent a downgrade with no predecessor", () => {
    const got = checkPeerReceipt(signed("act_1", "0".repeat(64)), {
      keyProvider: signedJwks(),
    });
    expect(got.rule).not.toBe("seq_downgrade");
  });
});

describe("acceptor: challenge", () => {
  it("refuses an unanswered challenge", () => {
    const { receipt, jwks, predecessor } = chained({ seq: 7 }, { seq: 8 });
    const got = checkPeerReceipt(receipt, {
      keyProvider: jwks,
      predecessor,
      challenge: "chal-abc",
    });
    expect(got.accepted).toBe(false);
    expect(got.rule).toBe("challenge");
  });

  it("refuses the wrong challenge", () => {
    const { receipt, jwks, predecessor } = chained(
      { seq: 7 },
      { seq: 8, challenge_nonce: "chal-WRONG" },
    );
    const got = checkPeerReceipt(receipt, {
      keyProvider: jwks,
      predecessor,
      challenge: "chal-abc",
    });
    expect(got.accepted).toBe(false);
    expect(got.rule).toBe("challenge");
    expect(got.failureClass).toBe("invalid");
  });

  it("admits the matching challenge", () => {
    const { receipt, jwks, predecessor } = chained(
      { seq: 7 },
      { seq: 8, challenge_nonce: "chal-abc" },
    );
    const got = checkPeerReceipt(receipt, {
      keyProvider: jwks,
      predecessor,
      challenge: "chal-abc",
    });
    expect(got.accepted, got.reason).toBe(true);
  });

  it("does not invent a mismatch when it issued no challenge", () => {
    const { receipt, jwks, predecessor } = chained(
      { seq: 7 },
      { seq: 8, challenge_nonce: "chal-other" },
    );
    const got = checkPeerReceipt(receipt, { keyProvider: jwks, predecessor });
    expect(got.accepted, got.reason).toBe(true);
  });
});

describe("acceptor: rule order is deterministic", () => {
  it("reports the verifier ahead of the acceptor rules", () => {
    const { receipt, jwks, predecessor } = chained(
      { seq: 7 },
      { seq: 11, expires_at: "2000-01-01T00:00:00Z" },
    );
    const got = checkPeerReceipt(receipt, { keyProvider: jwks, predecessor });
    expect(got.accepted).toBe(false);
    expect(got.rule).toBe("verifier");
    expect(got.firstFailingEdge).toBe("seq");
  });

  it("gives the same decision for the same inputs", () => {
    const { receipt, jwks, predecessor } = vec("asqav-18-seq-gap");
    const a = checkPeerReceipt(receipt, { keyProvider: jwks, predecessor });
    const b = checkPeerReceipt(receipt, { keyProvider: jwks, predecessor });
    expect(a).toEqual(b);
  });
});

describe("acceptor middleware (Connect/Express adapter)", () => {
  function drive(mw: ReturnType<typeof acceptorMiddleware>, headers: Record<string, unknown>, path = "/act") {
    let status: number | null = null;
    let body: unknown = null;
    let reached = false;
    const res = {
      status(code: number) {
        status = code;
        return {
          json(payload: unknown) {
            body = payload;
            return payload;
          },
        };
      },
      locals: {} as Record<string, unknown>,
    };
    mw({ headers, path }, res, () => {
      reached = true;
    });
    return { status, body, reached, locals: res.locals };
  }

  it("refuses a request carrying no receipt", () => {
    // Fails closed: admitting unsigned yet refusing badly-signed is worse than
    // no middleware, since the cheapest bypass is to send nothing
    const got = drive(acceptorMiddleware(), {});
    expect(got.status).toBe(403);
    expect(got.reached).toBe(false);
    expect((got.body as { reason: string }).reason).toContain("no peer receipt");
  });

  it("refuses a junk receipt header", () => {
    const got = drive(acceptorMiddleware(), { "x-asqav-receipt": "not-json-at-all" });
    expect(got.status).toBe(403);
    expect(got.reached).toBe(false);
  });

  it("a refused receipt never reaches the handler", () => {
    const { receipt, jwks, predecessor } = chained({ seq: 7 }, { seq: 11 });
    const mw = acceptorMiddleware({ keyProvider: jwks, predecessorFor: () => predecessor });
    const got = drive(mw, { "x-asqav-receipt": JSON.stringify(receipt) });
    expect(got.status).toBe(403);
    expect(got.reached).toBe(false);
  });

  it("an admissible receipt reaches the handler", () => {
    // Control: without it the middleware could refuse everything and pass
    const { receipt, jwks, predecessor } = chained({ seq: 7 }, { seq: 8 });
    const mw = acceptorMiddleware({ keyProvider: jwks, predecessorFor: () => predecessor });
    const got = drive(mw, { "x-asqav-receipt": JSON.stringify(receipt) });
    expect(got.reached).toBe(true);
    expect(got.status).toBeNull();
  });

  it("accepts a base64-wrapped receipt", () => {
    const { receipt, jwks, predecessor } = chained({ seq: 7 }, { seq: 8 });
    const mw = acceptorMiddleware({ keyProvider: jwks, predecessorFor: () => predecessor });
    const packed = Buffer.from(JSON.stringify(receipt), "utf-8").toString("base64");
    expect(drive(mw, { "x-asqav-receipt": packed }).reached).toBe(true);
  });

  it("passes an exempt path through", () => {
    const mw = acceptorMiddleware({ exemptPaths: ["/health"] });
    expect(drive(mw, {}, "/health").reached).toBe(true);
  });

  it("hands the decision to the handler", () => {
    const { receipt, jwks, predecessor } = chained({ seq: 7 }, { seq: 8 });
    const mw = acceptorMiddleware({ keyProvider: jwks, predecessorFor: () => predecessor });
    const got = drive(mw, { "x-asqav-receipt": JSON.stringify(receipt) });
    expect((got.locals.asqavAcceptorDecision as { accepted: boolean }).accepted).toBe(true);
  });

  it("refuses an out-of-domain integer before the hook can see it", () => {
    // Criterion 686: 2**53+1 must die at the parse boundary, never rounded
    // into an identifier nobody sent and handed to predecessorFor
    const seen: unknown[] = [];
    const mw = acceptorMiddleware({
      predecessorFor: (receipt) => {
        seen.push(receipt.probe);
        return null;
      },
    });
    const got = drive(mw, { "x-asqav-receipt": '{"probe":9007199254740993}' });
    expect(got.status).toBe(403);
    expect(got.reached).toBe(false);
    expect(seen).toEqual([]);
    expect(seen).not.toContain(9007199254740992);
  });

  it("still hands a boundary integer to the hook", () => {
    // The control: 2**53-1 is inside the profile, so decode succeeds and the
    // hook runs; the verifier may still refuse the unsigned receipt afterwards
    let calls = 0;
    const mw = acceptorMiddleware({
      predecessorFor: () => {
        calls += 1;
        return null;
      },
    });
    drive(mw, { "x-asqav-receipt": '{"probe":9007199254740991}' });
    expect(calls).toBe(1);
  });

  it("refuses an out-of-domain integer wrapped in base64", () => {
    let calls = 0;
    const mw = acceptorMiddleware({
      predecessorFor: () => {
        calls += 1;
        return null;
      },
    });
    const packed = Buffer.from('{"probe":9007199254740993}', "utf-8").toString("base64");
    const got = drive(mw, { "x-asqav-receipt": packed });
    expect(got.status).toBe(403);
    expect(got.reached).toBe(false);
    expect(calls).toBe(0);
  });
});
