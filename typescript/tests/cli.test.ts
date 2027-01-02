import { existsSync, mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from "node:fs";
import type { FileHandle } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { NOT_PROVEN, runCli } from "../src/cli.js";
import { _resetForTests, init } from "../src/index.js";
import { FIRST_RECEIPT_SEED } from "../src/replay.js";
import { jsonResponse } from "./helpers/jsonResponse.js";
import { BAD_ID, ENCODED_ID } from "./helpers/pathIds.js";

interface KeyFileFaults {
  mode?: number;
  writeError?: string;
  closeError?: string;
  unlinkError?: string;
  writes: number;
}
const keyFile = vi.hoisted((): KeyFileFaults => ({ writes: 0 }));

// The real file system with the faults that keyFile asks for
vi.mock("node:fs/promises", async (importOriginal) => {
  const actual = await importOriginal<typeof import("node:fs/promises")>();
  const open = async (...args: Parameters<typeof actual.open>) => {
    const handle = await actual.open(...args);
    return {
      chmod: (mode: number) => handle.chmod(mode),
      stat: async () => ({ mode: keyFile.mode ?? (await handle.stat()).mode }),
      writeFile: async (data: Uint8Array) => {
        keyFile.writes += 1;
        await handle.writeFile(keyFile.writeError ? data.subarray(0, 8) : data);
        if (keyFile.writeError) throw new Error(keyFile.writeError);
      },
      close: async () => {
        await handle.close();
        if (keyFile.closeError) throw new Error(keyFile.closeError);
      },
    } as unknown as FileHandle;
  };
  const unlink = async (path: string) => {
    if (keyFile.unlinkError) throw new Error(keyFile.unlinkError);
    await actual.unlink(path);
  };
  return { ...actual, open, unlink };
});

describe("asqav CLI (TypeScript)", () => {
  let exitSpy: ReturnType<typeof vi.spyOn>;
  let stdoutSpy: ReturnType<typeof vi.spyOn>;
  let stderrSpy: ReturnType<typeof vi.spyOn>;

  beforeEach(() => {
    _resetForTests();
    process.env.ASQAV_API_KEY = "sk_test";
    exitSpy = vi.spyOn(process, "exit").mockImplementation(((code?: number) => {
      throw new Error(`__EXIT__${code ?? 0}`);
    }) as never);
    stdoutSpy = vi.spyOn(process.stdout, "write").mockImplementation(() => true);
    stderrSpy = vi.spyOn(process.stderr, "write").mockImplementation(() => true);
  });

  afterEach(() => {
    delete process.env.ASQAV_API_KEY;
    vi.restoreAllMocks();
  });

  function output(): string {
    const out = stdoutSpy.mock.calls.map((c: unknown[]) => String(c[0])).join("");
    const err = stderrSpy.mock.calls.map((c: unknown[]) => String(c[0])).join("");
    return out + err;
  }

  it("prints version with --version", async () => {
    await expect(runCli(["--version"])).resolves.not.toThrow();
    expect(output()).toMatch(/asqav 0\.\d+\.\d+/);
  });

  it("prints help with --help", async () => {
    await runCli(["--help"]);
    expect(output()).toContain("AI agent governance CLI");
    expect(output()).toContain("preflight");
    expect(output()).toContain("compliance");
  });

  it("requires ASQAV_API_KEY for agents list", async () => {
    delete process.env.ASQAV_API_KEY;
    try {
      await runCli(["agents", "list"]);
    } catch (e) {
      // process.exit mocked via throw
    }
    expect(output()).toContain("ASQAV_API_KEY");
    expect(exitSpy).toHaveBeenCalledWith(1);
  });

  it("runs preflight on the free tier without a tier gate", async () => {
    const fetchSpy = vi
      .spyOn(globalThis, "fetch")
      // Agent.get
      .mockResolvedValueOnce(
        jsonResponse({
          agent_id: "agt_x",
          name: "n",
          public_key: "pk",
          key_id: "kid",
          algorithm: "ml-dsa-65",
          capabilities: [],
          created_at: "2026-01-01T00:00:00Z",
        }),
      )
      // /agents/{id}/status
      .mockResolvedValueOnce(jsonResponse({ revoked: false, suspended: false }))
      // /policies
      .mockResolvedValueOnce(jsonResponse([]));

    try {
      await runCli(["preflight", "agt_x", "data:read"]);
    } catch (e) {
      // CLEARED -> no exit; BLOCKED -> exit 1; either way swallowed
    }
    expect(output()).toMatch(/CLEARED|BLOCKED/);
    expect(output()).not.toMatch(/Pro tier/);
    expect(output()).not.toMatch(/Upgrade/);
    // No /account gate call; the first request is Agent.get
    const firstUrl = String(fetchSpy.mock.calls[0]?.[0] ?? "");
    expect(firstUrl).not.toContain("/account");
  });

  it("compliance frameworks lists static set", async () => {
    await runCli(["compliance", "frameworks"]);
    const out = output();
    expect(out).toContain("eu_ai_act");
    expect(out).toContain("dora");
    expect(out).toContain("nydfs_500");
    expect(out).toContain("colorado_ai");
    expect(out).toContain("texas_traiga");
    expect(out).toContain("nist_ai_rmf");
    expect(out).toContain("circia");
    expect(out).toContain("hipaa_security");
    expect(out).toContain("sec_17a4a");
    expect(out).toContain("sec_17a4b");
  });

  it("rejects unknown command with usage hint", async () => {
    try {
      await runCli(["does-not-exist"]);
    } catch {
      // exit
    }
    expect(output()).toMatch(/Unknown command/);
    expect(exitSpy).toHaveBeenCalledWith(1);
  });

  it("verify --output text surfaces IETF VerificationDetail axes", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonResponse({
        signature_id: "sig_1",
        agent_id: "agt_1",
        agent_name: "agt-1",
        action_id: "act_1",
        action_type: "x.y",
        signature: "sig",
        algorithm: "ml-dsa-65",
        signed_at: "2026-05-04T00:00:00Z",
        verified: true,
        verification_url: "https://verify.example/sig_1",
        verification_detail: {
          signer_key_match: true,
          signature_valid: true,
          algorithm_match: true,
          agent_active: true,
          validation_label: "valid",
          chain_valid: true,
          anchor_status_ots: "pending",
          anchor_status_rfc3161: "valid",
          signed_at_skew_seconds: 0.5,
        },
      }),
    );
    await runCli(["verify", "sig_1"]);
    const out = output();
    expect(out).toContain("Chain valid: true");
    expect(out).toContain("Anchor (OTS): pending");
    expect(out).toContain("Anchor (RFC 3161): valid");
    expect(out).toContain("signed_at skew: 0.5");
  });

  it("verify --output json emits the full detail", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonResponse({
        signature_id: "sig_2",
        agent_id: "agt_2",
        algorithm: "ed25519",
        signed_at: "2026-05-04T00:00:00Z",
        verified: true,
        verification_detail: {
          signer_key_match: true,
          signature_valid: true,
          algorithm_match: true,
          agent_active: true,
          validation_label: "valid",
          chain_valid: true,
          anchor_status_ots: "valid",
          anchor_status_rfc3161: "valid",
          signed_at_skew_seconds: 0,
        },
      }),
    );
    await runCli(["verify", "sig_2", "--output", "json"]);
    const parsed = JSON.parse(output());
    expect(parsed.signatureId).toBe("sig_2");
    expect(parsed.verificationDetail.chainValid).toBe(true);
    expect(parsed.verificationDetail.anchorStatusOts).toBe("valid");
  });

  // NEGCTL: no NOT_PROVEN print fails this test
  it("verify text prints both not-proven lines", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonResponse({
        signature_id: "sig_proven",
        agent_id: "agt_1",
        agent_name: "agt-1",
        action_type: "x.y",
        algorithm: "ml-dsa-65",
        signed_at: "2026-05-04T00:00:00Z",
        verified: true,
        verification_detail: {
          signer_key_match: true,
          signature_valid: true,
          algorithm_match: true,
          agent_active: true,
          validation_label: "valid",
          chain_valid: true,
          anchor_status_ots: "valid",
          anchor_status_rfc3161: "valid",
          signed_at_skew_seconds: 0,
        },
      }),
    );
    await runCli(["verify", "sig_proven"]);
    let out = output();
    expect(out).toContain("Key binding: matches");
    expect(out).toContain("Algorithm: matches");
    expect(out).toContain("Chain link: valid");
    expect(out).toContain("Anchor (OTS): valid (Bitcoin)");
    expect(out).toContain("Anchor (RFC 3161): valid (TSA)");
    expect(out).toContain(NOT_PROVEN[0]);
    expect(out).toContain(NOT_PROVEN[1]);
    expect(out).toContain("Not proven by this receipt:");

    stdoutSpy.mockClear();
    stderrSpy.mockClear();
    fetchSpy.mockResolvedValueOnce(
      jsonResponse({
        signature_id: "sig_bad",
        agent_id: "agt_1",
        algorithm: "ml-dsa-65",
        signed_at: "2026-05-04T00:00:00Z",
        verified: false,
        verification_detail: {
          signer_key_match: false,
          signature_valid: false,
          algorithm_match: true,
          agent_active: true,
          validation_label: "invalid_signature",
        },
      }),
    );
    try {
      await runCli(["verify", "sig_bad"]);
    } catch {
      // exit
    }
    out = output();
    expect(out).toContain(NOT_PROVEN[0]);
    expect(out).toContain(NOT_PROVEN[1]);

    stdoutSpy.mockClear();
    stderrSpy.mockClear();
    fetchSpy.mockResolvedValueOnce(
      jsonResponse({
        signature_id: "sig_pending",
        agent_id: "agt_1",
        algorithm: "ml-dsa-65",
        signed_at: "2026-05-04T00:00:00Z",
        verified: false,
        verification_detail: {
          signer_key_match: true,
          signature_valid: true,
          algorithm_match: true,
          agent_active: true,
          validation_label: "anchor_pending",
          anchor_status_ots: "pending",
        },
      }),
    );
    await runCli(["verify", "sig_pending"]);
    out = output();
    expect(out).toContain(NOT_PROVEN[0]);
    expect(out).toContain(NOT_PROVEN[1]);

    stdoutSpy.mockClear();
    stderrSpy.mockClear();
    fetchSpy.mockResolvedValueOnce(
      jsonResponse({
        signature_id: "sig_no_detail",
        agent_id: "agt_1",
        algorithm: "ml-dsa-65",
        signed_at: "2026-05-04T00:00:00Z",
        verified: true,
      }),
    );
    await runCli(["verify", "sig_no_detail"]);
    out = output();
    expect(out).toContain(NOT_PROVEN[0]);
    expect(out).toContain(NOT_PROVEN[1]);
  });

  // NEGCTL: no not_proven in json fails the deep equality
  it("verify json carries not_proven", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonResponse({
        signature_id: "sig_json",
        agent_id: "agt_1",
        algorithm: "ml-dsa-65",
        signed_at: "2026-05-04T00:00:00Z",
        verified: true,
      }),
    );
    await runCli(["verify", "sig_json", "--output", "json"]);
    const parsed = JSON.parse(output());
    expect(parsed.not_proven).toEqual(NOT_PROVEN);
    expect(parsed.not_proven).toHaveLength(2);
  });

  it("not-proven wording matches the Python CLI", () => {
    const pythonCli = readFileSync(
      resolve(__dirname, "..", "..", "python", "src", "asqav", "cli.py"),
      "utf8",
    );
    const joined = pythonCli.replace(/"\s*\n\s*"/g, "");
    for (const line of NOT_PROVEN) expect(joined).toContain(line);
  });

  it("sign rejects --policy-decision deny without --reason", async () => {
    try {
      await runCli([
        "sign",
        "--agent-id", "agt_x",
        "--action-type", "x.y",
        "--policy-decision", "deny",
      ]);
    } catch {
      // exit
    }
    expect(output()).toContain("--reason is required");
    expect(exitSpy).toHaveBeenCalledWith(1);
  });

  it("sign exits with usage when --agent-id missing", async () => {
    try {
      await runCli(["sign", "--action-type", "x.y"]);
    } catch {
      // exit
    }
    expect(output()).toContain("Usage: asqav sign");
    expect(exitSpy).toHaveBeenCalledWith(1);
  });

  it("sign prints text output and surfaces compliance fields", async () => {
    vi.spyOn(globalThis, "fetch")
      // Agent.get
      .mockResolvedValueOnce(
        jsonResponse({
          agent_id: "agt_x",
          name: "n",
          public_key: "pk",
          key_id: "kid",
          algorithm: "ml-dsa-65",
          capabilities: [],
          created_at: "2026-01-01T00:00:00Z",
        }),
      )
      // /agents/{id}/sign
      .mockResolvedValueOnce(
        jsonResponse({
          signature: "sig_b64",
          signature_id: "sig_1",
          action_id: "act_1",
          timestamp: "2026-05-04T00:00:00Z",
          verification_url: "https://verify.example/sig_1",
          algorithm: "ml-dsa-65",
          policy_digest: "sha256:abc",
          compliance_mode: true,
          receipt_type: "protectmcp:decision",
          action_ref: "sha256:def",
          previous_receipt_hash: "0".repeat(64),
          decision: "allow",
        }),
      );
    await runCli([
      "sign",
      "--agent-id", "agt_x",
      "--action-type", "x.y",
      "--session-id", "sess_1",
    ]);
    const out = output();
    expect(out).toContain("signature_id: sig_1");
    expect(out).toContain("compliance_mode: true");
    expect(out).toContain("receipt_type:  protectmcp:decision");
    expect(out).toContain("action_ref:    sha256:def");
    expect(out).toContain("decision:      allow");
    expect(out).toContain("policy_digest: sha256:abc");
    expect(out).toContain("verify_url:   https://verify.example/sig_1");
  });

  it("sign --output json emits the camelCase payload", async () => {
    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        jsonResponse({
          agent_id: "agt_y",
          name: "n",
          public_key: "pk",
          key_id: "kid",
          algorithm: "ed25519",
          capabilities: [],
          created_at: "2026-01-01T00:00:00Z",
        }),
      )
      .mockResolvedValueOnce(
        jsonResponse({
          signature: "sig_b64",
          signature_id: "sig_2",
          action_id: "act_2",
          timestamp: "2026-05-04T00:00:00Z",
          verification_url: "https://verify.example/sig_2",
          algorithm: "ed25519",
        }),
      );
    await runCli([
      "sign",
      "--agent-id", "agt_y",
      "--action-type", "x.y",
      "--no-compliance-mode",
      "--output", "json",
      "--decision", "allow",
    ]);
    const parsed = JSON.parse(output());
    expect(parsed.signatureId).toBe("sig_2");
    expect(parsed.algorithm).toBe("ed25519");
  });

  it("audit-pack policy normalizes a bare 64-hex digest", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({
        digest: "sha256:" + "a".repeat(64),
        organization_id: "org_x",
        agent_id: "agt_x",
        action_type: "payment.wire_transfer",
        artefact: { rule: "deny_over_500k" },
        created_at: "2026-04-01T00:00:00Z",
      }),
    );
    await runCli(["audit-pack", "policy", "a".repeat(64), "--output", "text"]);
    expect(fetchSpy.mock.calls[0]?.[0]).toContain(`/audit-pack/policy/sha256:${"a".repeat(64)}`);
    expect(output()).toContain("deny_over_500k");
  });

  it("payloads erase requires --yes", async () => {
    try {
      await runCli(["payloads", "erase", "sig_abc"]);
    } catch {
      // exit
    }
    expect(output()).toContain("Refusing to erase without --yes");
    expect(exitSpy).toHaveBeenCalledWith(1);
  });

  it("payloads erase --yes calls DELETE", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(null, { status: 204 }),
    );
    await runCli(["payloads", "erase", "sig_abc", "--yes"]);
    expect(fetchSpy.mock.calls[0]?.[0]).toContain("/signatures/payloads/sig_abc");
    expect((fetchSpy.mock.calls[0]?.[1] as RequestInit).method).toBe("DELETE");
    expect(output()).toContain("Payload erased for sig_abc");
  });

  it("org set-compliance-strict requires exactly one of --enable / --disable", async () => {
    try {
      await runCli(["org", "set-compliance-strict", "org_x"]);
    } catch {
      // exit
    }
    expect(output()).toContain("exactly one of --enable or --disable");
    expect(exitSpy).toHaveBeenCalledWith(1);
  });

  it("org set-compliance-strict --enable patches the org", async () => {
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({ id: "org_x", compliance_mode_strict: true }),
    );
    await runCli(["org", "set-compliance-strict", "org_x", "--enable"]);
    const init = fetchSpy.mock.calls[0]?.[1] as RequestInit;
    expect(init.method).toBe("PATCH");
    expect(JSON.parse(init.body as string)).toEqual({ compliance_mode_strict: true });
    expect(output()).toContain("compliance_mode_strict enabled");
  });

  it("keys generate ed25519 emits an SPKI DER public key", async () => {
    await runCli(["keys", "generate", "--algorithm", "ed25519"]);
    expect(output()).toContain("public key (SPKI DER, base64)");
  });

  it("keys generate ml-dsa-65 errors with server-side hint", async () => {
    try {
      await runCli(["keys", "generate", "--algorithm", "ml-dsa-65"]);
    } catch {
      // exit
    }
    expect(output()).toContain("server-side");
    expect(exitSpy).toHaveBeenCalledWith(1);
  });

  it("migrate run refuses without ASQAV_MAINTENANCE_KEY", async () => {
    delete process.env.ASQAV_MAINTENANCE_KEY;
    try {
      await runCli(["migrate", "run", "v3-20"]);
    } catch {
      // exit
    }
    expect(output()).toContain("ASQAV_MAINTENANCE_KEY");
    expect(exitSpy).toHaveBeenCalledWith(1);
  });

  it("migrate run rejects unsupported migrations", async () => {
    process.env.ASQAV_MAINTENANCE_KEY = "mk_test";
    try {
      await runCli(["migrate", "run", "v9-99"]);
    } catch {
      // exit
    }
    delete process.env.ASQAV_MAINTENANCE_KEY;
    expect(output()).toContain("unsupported migration");
    expect(exitSpy).toHaveBeenCalledWith(1);
  });

  it("migrate run v3-22 POSTs with X-Maintenance-Key", async () => {
    process.env.ASQAV_MAINTENANCE_KEY = "mk_test";
    const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue(
      jsonResponse({ status: "ok", applied: 1, migration: "v3-22" }),
    );
    await runCli(["migrate", "run", "v3-22"]);
    delete process.env.ASQAV_MAINTENANCE_KEY;
    const url = fetchSpy.mock.calls[0]?.[0] as string;
    const init = fetchSpy.mock.calls[0]?.[1] as RequestInit;
    expect(url).toContain("/maintenance/run-migration-v3-22");
    expect((init.headers as Record<string, string>)["X-Maintenance-Key"]).toBe("mk_test");
    expect(output()).toContain("v3-22");
  });

  it("replay-verify --strict rejects synthetic-shape steps", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonResponse({
        steps: [
          { signature_id: "sig_1" /* no signed_envelope */ },
        ],
      }),
    );
    try {
      await runCli(["replay-verify", "agt_x", "sess_x", "--strict"]);
    } catch {
      // exit
    }
    expect(output()).toContain("strict mode FAILED");
    expect(exitSpy).toHaveBeenCalledWith(1);
  });

  it("replay-verify rejects synthetic-shape steps even without --strict", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      jsonResponse({
        steps: [{ signature_id: "sig_1" /* no signed_envelope */ }],
      }),
    );
    try {
      await runCli(["replay-verify", "agt_x", "sess_x"]);
    } catch {
      // exit
    }
    expect(exitSpy).toHaveBeenCalledWith(1);
  });

  describe("credential and key file guards", () => {
    const HTTPS_BASE = "https://api.example.test";

    beforeEach(() => {
      process.env.ASQAV_API_URL = HTTPS_BASE;
      process.env.ASQAV_SESSION_TOKEN = "jwt_admin";
      process.env.ASQAV_MAINTENANCE_KEY = "mk_test";
    });

    afterEach(() => {
      delete process.env.ASQAV_API_URL;
      delete process.env.ASQAV_SESSION_TOKEN;
      delete process.env.ASQAV_MAINTENANCE_KEY;
    });

    const refused = (argv: string[]) => expect(runCli(argv)).rejects.toThrow(/^__EXIT__1$/);

    it("halt over plain http exits 1 before any fetch", async () => {
      process.env.ASQAV_API_URL = "http://api.example.test";
      const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue(jsonResponse({}));
      exitSpy.mockImplementation((() => {
        throw new Error("planted");
      }) as never);
      await expect(runCli(["org", "halt", "org_1", "--yes"])).rejects.toThrow(/^planted$/);
      expect(exitSpy).toHaveBeenCalledWith(1);
      expect(output()).toContain("Error: URL must use https");
      expect(fetchSpy).not.toHaveBeenCalled();
    });

    it.each([
      ["A".repeat(64), "a".repeat(64)],
      [`sha256:${"b".repeat(64)}`, "b".repeat(64)],
    ])("audit-pack policy fetches the digest %s", async (digest, hex) => {
      const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue(jsonResponse({}));
      await runCli(["audit-pack", "policy", digest]);
      expect(fetchSpy.mock.calls.map((c) => c[0])).toEqual([
        `${HTTPS_BASE}/audit-pack/policy/sha256:${hex}`,
      ]);
    });

    it.each(["sha256:x/../../agents", "sha256:a?b", `sha256:${"a".repeat(64)}\n`])(
      "audit-pack policy refuses the digest %j without fetching",
      async (digest) => {
        const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue(jsonResponse({}));
        await refused(["audit-pack", "policy", digest]);
        expect(output()).toContain("digest must be");
        expect(fetchSpy).not.toHaveBeenCalled();
      },
    );

    it.each([["agents", "list"], ["verify", "sig_1"], ["init", "--demo"]])(
      "%s %s sends to the base in force, not to an earlier init()'s",
      async (...argv) => {
        init({ apiKey: "sk_test", baseUrl: "https://earlier.example.test" });
        const fetchSpy = vi
          .spyOn(globalThis, "fetch")
          .mockImplementation(async () => jsonResponse({}, 404));
        await refused(argv);
        expect(fetchSpy.mock.calls.map((c) => new URL(String(c[0])).origin)).toEqual([HTTPS_BASE]);
      },
    );

    it.each([
      ["agents", "revoke", ".."],
      ["sessions", "end", ".."],
      ["replay", "..", "ses_1"],
      ["replay", "agt_1", ".."],
      ["replay-verify", "..", "ses_1"],
      ["preflight", "..", "data:read"],
      ["budget", "check", "--agent-id", "..", "--limit", "1", "--estimated-cost", "1"],
      ["budget", "record", "--agent-id", "..", "--action", "a", "--limit", "1", "--actual-cost", "1"],
      ["approve", "..", "ent_1"],
      ["sign", "--agent-id", "..", "--action-type", "api:call"],
      ["payloads", "erase", "..", "--yes"],
      ["org", "set-compliance-strict", "..", "--enable"],
      ["org", "halt", "..", "--yes"],
      ["org", "resume", ".."],
      ["verify", ".."],
    ])("%s %s refuses the id .. in one line, without a request", async (...argv) => {
      const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue(jsonResponse({}));
      await refused(argv);
      const line = /^Error[^\n]*: refusing path identifier "\.\.": not a valid id\n$/;
      expect(stderrSpy.mock.calls.map((c: unknown[]) => c[0])).toEqual([expect.stringMatching(line)]);
      expect(fetchSpy).not.toHaveBeenCalled();
    });

    const ownRequests = [
      ["org", "halt", "org_1", "--yes"],
      ["org", "resume", "org_1"],
      ["migrate", "run", "v3-22"],
    ];

    describe.each(["http://api.example.test", "https://"])("with the base %s", (base) => {
      it.each(ownRequests)("%s %s refuses it without fetching", async (...argv) => {
        process.env.ASQAV_API_URL = base;
        const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue(jsonResponse({}));
        await refused(argv);
        expect(output()).toContain("Error: URL must use https");
        expect(fetchSpy).not.toHaveBeenCalled();
      });
    });

    it.each(ownRequests)("%s %s refuses a redirect", async (...argv) => {
      const fetchSpy = vi
        .spyOn(globalThis, "fetch")
        .mockResolvedValue(new Response("{}", { status: 302, headers: { Location: "/evil" } }));
      await refused(argv);
      expect(output()).toContain("Error: refusing redirect");
      expect(fetchSpy.mock.calls.map((c) => c[1]?.redirect)).toEqual(["manual"]);
    });

    it.each([
      [["sessions", "end", BAD_ID], `/sessions/${ENCODED_ID}`],
      [["replay", BAD_ID, BAD_ID], `/agents/${ENCODED_ID}/sessions/${ENCODED_ID}/replay`],
      [["approve", BAD_ID, "ent_1"], `/sessions/${ENCODED_ID}/approve`],
      [["payloads", "erase", BAD_ID, "--yes"], `/signatures/payloads/${ENCODED_ID}`],
      [["org", "set-compliance-strict", BAD_ID, "--enable"], `/orgs/${ENCODED_ID}`],
      [["org", "halt", BAD_ID, "--yes"], `/orgs/${ENCODED_ID}/emergency-halt`],
      [["org", "resume", BAD_ID], `/orgs/${ENCODED_ID}/emergency-halt/deactivate`],
      [["replay-verify", BAD_ID, BAD_ID], `/agents/${ENCODED_ID}/sessions/${ENCODED_ID}/replay`],
    ])("%j keeps an id in one path segment", async (argv, path) => {
      // One step that links to the seed, so replay-verify succeeds too
      const step = { signed_envelope: { previousReceiptHash: FIRST_RECEIPT_SEED } };
      const fetchSpy = vi.spyOn(globalThis, "fetch").mockResolvedValue(jsonResponse({ steps: [step] }));
      await expect(runCli(argv)).resolves.toBeUndefined();
      expect(fetchSpy.mock.calls.map((c) => c[0])).toEqual([`${HTTPS_BASE}${path}`]);
    });

    describe("keys generate --out", () => {
      const platform = process.platform;
      const posix = platform !== "win32";
      let dir: string;
      let out: string;
      const generate = () => ["keys", "generate", "--algorithm", "ed25519", "--out", out];

      beforeEach(() => {
        dir = mkdtempSync(join(tmpdir(), "asqav-key-"));
        out = join(dir, "priv.der");
      });

      afterEach(() => {
        rmSync(dir, { recursive: true, force: true });
        Object.defineProperty(process, "platform", { value: platform });
        const cleared = { mode: undefined, writeError: "", closeError: "", unlinkError: "" };
        Object.assign(keyFile, cleared, { writes: 0 });
      });

      it("never overwrites a file", async () => {
        writeFileSync(out, "the key in use");
        await refused(generate());
        expect(readFileSync(out, "utf8")).toBe("the key in use");
        expect(output()).not.toContain("written to");
      });

      it.runIf(posix)("writes an owner-only file and says so", async () => {
        await runCli(generate());
        expect(statSync(out).mode & 0o777).toBe(0o600);
        expect(readFileSync(out).length).toBeGreaterThan(0);
        expect(output()).toContain(`written to ${out} (mode 0600).`);
      });

      it("claims no mode on Windows, where none is checked", async () => {
        Object.defineProperty(process, "platform", { value: "win32" });
        keyFile.mode = 0o100666;
        await runCli(generate());
        expect(readFileSync(out).length).toBeGreaterThan(0);
        expect(output()).toContain(`written to ${out}.`);
        expect(output()).not.toContain("0600");
      });

      it.runIf(posix)("refuses a wider mode before the key is written", async () => {
        keyFile.mode = 0o100644;
        await refused(generate());
        expect(output()).toContain("file mode is not 0600");
        expect(keyFile.writes).toBe(0);
        expect(existsSync(out)).toBe(false);
      });

      it.each([
        ["write", { writeError: "disk full" }, "disk full"],
        ["close", { closeError: "close failed" }, "close failed"],
        ["write and close", { writeError: "disk full", closeError: "close failed" }, "disk full; close failed"],
      ])("removes the file and reports a failed %s", async (_step, faults, reported) => {
        Object.assign(keyFile, faults);
        await refused(generate());
        expect(output()).toContain(reported);
        expect(output()).not.toContain("written to");
        expect(keyFile.writes).toBe(1);
        expect(existsSync(out)).toBe(false);
      });

      it("reports a partial file it could not remove", async () => {
        Object.assign(keyFile, { writeError: "disk full", unlinkError: "unlink refused" });
        await refused(generate());
        expect(output()).toContain("disk full");
        expect(output()).toContain("unlink refused");
        expect(output()).not.toContain("written to");
        expect(readFileSync(out).length).toBe(8);
      });
    });
  });
});
