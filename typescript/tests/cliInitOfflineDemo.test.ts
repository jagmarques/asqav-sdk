import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { runCli, runOfflineInitDemo, verifyOfflineInitDemo } from "../src/cli.js";
import { _resetForTests } from "../src/index.js";

describe("asqav init offline cryptographic demo (TypeScript)", () => {
  let exitSpy: ReturnType<typeof vi.spyOn>;
  let stdoutSpy: ReturnType<typeof vi.spyOn>;
  let stderrSpy: ReturnType<typeof vi.spyOn>;
  const tempDirs: string[] = [];
  const savedEnv: Record<string, string | undefined> = {};
  const ENV_KEYS = ["ASQAV_CREDENTIALS_PATH", "ASQAV_API_KEY", "ASQAV_API_BASE", "ASQAV_API_URL"];

  beforeEach(() => {
    _resetForTests();
    for (const k of ENV_KEYS) savedEnv[k] = process.env[k];
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "asqav-init-ts-"));
    tempDirs.push(tmp);
    process.env.ASQAV_CREDENTIALS_PATH = path.join(tmp, "credentials");
    delete process.env.ASQAV_API_KEY;
    delete process.env.ASQAV_API_BASE;
    delete process.env.ASQAV_API_URL;

    exitSpy = vi.spyOn(process, "exit").mockImplementation(((code?: number) => {
      throw new Error(`__EXIT__${code ?? 0}`);
    }) as never);
    stdoutSpy = vi.spyOn(process.stdout, "write").mockImplementation((() => true) as never);
    stderrSpy = vi.spyOn(process.stderr, "write").mockImplementation((() => true) as never);
  });

  afterEach(() => {
    for (const k of ENV_KEYS) {
      if (savedEnv[k] === undefined) delete process.env[k];
      else process.env[k] = savedEnv[k];
    }
    vi.restoreAllMocks();
    for (const d of tempDirs.splice(0)) fs.rmSync(d, { recursive: true, force: true });
    void exitSpy;
  });

  function output(): string {
    return (
      stdoutSpy.mock.calls.map((c: unknown[]) => String(c[0])).join("") +
      stderrSpy.mock.calls.map((c: unknown[]) => String(c[0])).join("")
    );
  }

  it("init --demo --json runs real offline Ed25519 sign + verify without API key", async () => {
    await runCli(["init", "--demo", "--json"]);
    const payload = JSON.parse(output()) as {
      mode: string;
      demo: {
        algorithm: string;
        verdict: string;
        verified: boolean;
        digest: string;
        signature: string;
        public_key_spki_b64: string;
        receipt: Record<string, unknown>;
      };
      next_steps: string[];
    };
    expect(payload.mode).toBe("offline");
    expect(payload.demo.algorithm).toBe("ed25519");
    expect(payload.demo.verdict).toBe("PASS");
    expect(payload.demo.verified).toBe(true);
    expect(payload.demo.digest).toMatch(/^sha256:[0-9a-f]{64}$/);
    expect(payload.next_steps).toContain("asqav login");
    expect(
      verifyOfflineInitDemo(
        payload.demo.receipt,
        payload.demo.signature,
        payload.demo.public_key_spki_b64,
      ),
    ).toBe(true);
  });

  it("rejects tampered receipt and corrupted signature", () => {
    const demo = runOfflineInitDemo("typescript");
    expect(verifyOfflineInitDemo(demo.receipt, demo.signature, demo.public_key_spki_b64)).toBe(true);
    expect(
      verifyOfflineInitDemo(
        { ...demo.receipt, action_type: "asqav:tampered" },
        demo.signature,
        demo.public_key_spki_b64,
      ),
    ).toBe(false);
    const sigBuf = Buffer.from(demo.signature, "base64");
    sigBuf[0] = (sigBuf[0] ?? 0) ^ 0xff;
    expect(
      verifyOfflineInitDemo(demo.receipt, sigBuf.toString("base64"), demo.public_key_spki_b64),
    ).toBe(false);
    expect(verifyOfflineInitDemo(demo.receipt, "short", demo.public_key_spki_b64)).toBe(false);
    expect(verifyOfflineInitDemo(demo.receipt, demo.signature, "not-a-valid-spki-key")).toBe(false);
  });
});
