import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { positional, runCli } from "../src/cli.js";
import { _resetForTests } from "../src/index.js";

function jsonResponse(body: unknown, status = 200): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json" } });
}

describe("TS CLI dogfood fixes", () => {
  let exitSpy: ReturnType<typeof vi.spyOn>;
  let stdoutSpy: ReturnType<typeof vi.spyOn>;
  let stderrSpy: ReturnType<typeof vi.spyOn>;
  const tempDirs: string[] = [];

  beforeEach(() => {
    _resetForTests();
    exitSpy = vi.spyOn(process, "exit").mockImplementation(((c?: number) => {
      throw new Error(`__EXIT__${c ?? 0}`);
    }) as never);
    stdoutSpy = vi.spyOn(process.stdout, "write").mockImplementation((() => true) as never);
    stderrSpy = vi.spyOn(process.stderr, "write").mockImplementation((() => true) as never);
  });

  afterEach(() => {
    delete process.env.ASQAV_API_KEY;
    vi.restoreAllMocks();
    for (const d of tempDirs.splice(0)) fs.rmSync(d, { recursive: true, force: true });
  });

  const out = () => stdoutSpy.mock.calls.map((c: unknown[]) => String(c[0])).join("");
  const err = () => stderrSpy.mock.calls.map((c: unknown[]) => String(c[0])).join("");

  it("init --help and -h print help to stdout without executing init or exiting 1", async () => {
    const tmp = fs.mkdtempSync(path.join(os.tmpdir(), "asqav-cli-help-"));
    tempDirs.push(tmp);
    const prevCwd = process.cwd();
    process.chdir(tmp);
    try {
      await expect(runCli(["init", "--help"])).resolves.toBeUndefined();
      expect(out()).toContain("Usage: asqav init");
      expect(out()).not.toContain("Detected framework:");
      expect(err()).toBe("");
      expect(exitSpy).not.toHaveBeenCalled();

      stdoutSpy.mockClear();
      await expect(runCli(["init", "--write", "--demo", "-h"])).resolves.toBeUndefined();
      expect(out()).toContain("Usage: asqav init");
      expect(err()).toBe("");
      expect(exitSpy).not.toHaveBeenCalled();
      expect(fs.existsSync(path.join(tmp, "asqav_governance.ts"))).toBe(false);
    } finally { process.chdir(prevCwd); }
  });

  it.each([
    [["audit-pack", "export", "--help"], "Usage: asqav audit-pack export"],
    [["audit-pack", "export", "-h"], "Usage: asqav audit-pack export"],
    [["audit-pack", "--help"], "Usage: asqav audit-pack"],
    [["verify", "--help"], "Usage: asqav verify"],
    [["verify", "-h"], "Usage: asqav verify"],
    [["replay-verify", "--help"], "Usage: asqav replay-verify"],
    [["sign", "--help"], "Usage: asqav sign"],
    [["agents", "--help"], "Usage: asqav agents"],
    [["agents", "create", "--help"], "Usage: asqav agents create"],
    [["payloads", "erase", "--help"], "Usage: asqav payloads erase"],
    [["org", "halt", "--help"], "Usage: asqav org halt"],
  ])("prints subcommand help for %j cleanly to stdout", async (argv, expected) => {
    await expect(runCli(argv)).resolves.toBeUndefined();
    expect(out()).toContain(expected);
    expect(err()).toBe("");
    expect(exitSpy).not.toHaveBeenCalled();
  });

  it("still rejects unknown commands even with --help", async () => {
    await expect(runCli(["does-not-exist", "--help"])).rejects.toThrow("__EXIT__1");
    expect(err()).toContain("Unknown command: does-not-exist");
    expect(exitSpy).toHaveBeenCalledWith(1);
  });

  it("positional() preserves args after boolean flags while skipping value-flag operands", () => {
    expect(positional(["--strict", "agt_1", "sess_1"])).toEqual(["agt_1", "sess_1"]);
    expect(positional(["--yes", "sig_1"])).toEqual(["sig_1"]);
    expect(positional(["--api-key", "sk_x", "agt_1"])).toEqual(["agt_1"]);
    expect(positional(["--api-key=sk_x", "agt_1"])).toEqual(["agt_1"]);
    expect(positional(["--output", "json", "--offline", "-", "--strict"])).toEqual(["-"]);
    expect(positional(["--strict", "--", "--not-a-flag", "pos_1"])).toEqual(["--not-a-flag", "pos_1"]);
    const boolFlags = [
      "--strict", "--yes", "--json", "--demo", "--local", "--write", "--verify", "--all",
      "--no-color", "--verbose", "--quiet", "--dry-run", "--force", "--raw", "--compact",
      "--pretty", "--offline", "--fail-closed", "--no-compliance-mode", "--no-only-compliance",
      "--enable", "--disable", "--y",
    ];
    for (const f of boolFlags) {
      expect(positional([f, "pos_1", "pos_2"])).toEqual(["pos_1", "pos_2"]);
      expect(positional(["pos_1", f, "pos_2"])).toEqual(["pos_1", "pos_2"]);
    }
  });

  it("routes replay-verify --strict and payloads erase --yes before positionals", async () => {
    process.env.ASQAV_API_KEY = "sk_test";
    const fetchSpy = vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(jsonResponse({ steps: [{ signature_id: "sig_1" }] }))
      .mockResolvedValueOnce(new Response(null, { status: 204 }));
    await expect(runCli(["replay-verify", "--strict", "agt_1", "sess_1"])).rejects.toThrow("__EXIT__1");
    expect(fetchSpy.mock.calls[0]?.[0]).toContain("/agents/agt_1/sessions/sess_1/replay");
    expect(out()).toContain("strict mode FAILED");
    await runCli(["payloads", "erase", "--yes", "sig_1"]);
    expect(fetchSpy.mock.calls[1]?.[0]).toContain("/signatures/payloads/sig_1");
    expect((fetchSpy.mock.calls[1]?.[1] as RequestInit).method).toBe("DELETE");
  });
});
