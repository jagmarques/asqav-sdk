// Preflight reads policy rules the way the API does: whole-text globs

import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { Agent, _resetForTests, init } from "../src/index.js";

interface Case {
  rule: string;
  action: string;
  server_blocks: boolean;
  cleared: boolean;
}

const table = resolve(__dirname, "..", "..", "contracts", "policy-rule-match.json");
const cases = (JSON.parse(readFileSync(table, "utf8")) as { cases: Case[] }).cases;

const json = (body: unknown): Response =>
  new Response(JSON.stringify(body), { headers: { "Content-Type": "application/json" } });

async function preflight(rule: string, action: string) {
  const policy = { is_active: true, action_pattern: rule, action: "block", name: "rule" };
  vi.spyOn(globalThis, "fetch")
    .mockResolvedValueOnce(json({ revoked: false, suspended: false }))
    .mockResolvedValueOnce(json([policy]));
  const agent = Agent.attach({
    agent_id: "agt_1",
    name: "test",
    public_key: "pk",
    key_id: "kid",
    algorithm: "ml-dsa-65",
    capabilities: [],
    created_at: "2026-01-01T00:00:00Z",
  });
  return agent.preflight(action);
}

describe("preflight policy rule match", () => {
  beforeEach(() => {
    _resetForTests();
    init({ apiKey: "sk_test", baseUrl: "https://stub.invalid/api/v1" });
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it("the table never clears what the API blocks", () => {
    expect(cases.length).toBeGreaterThan(0);
    expect(cases.filter((c) => c.server_blocks && c.cleared)).toEqual([]);
  });

  for (const c of cases) {
    it(JSON.stringify([c.rule, c.action]), async () => {
      const r = await preflight(c.rule, c.action);
      expect(r.checksComplete).toBe(true);
      expect(r.cleared).toBe(c.cleared);
      expect(r.policyAllowed).toBe(c.cleared);
    });
  }

  // The action goes out as given, so a set is also read before folding case
  it.each([
    ["env:[!a]", "env:A"],
    ["env:[A-z]", "env:_"],
  ])("NEGCTL rule %s blocks %s", async (rule, action) => {
    expect((await preflight(rule, action)).cleared).toBe(false);
  });
});
