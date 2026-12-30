// A signing failure after a tool ran never costs the caller its result or
// error; byte results and long messages match the Python SDK case by case
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AsqavCallbackHandler } from "../src/extras/langchain.js";
import { AsqavMastraHook } from "../src/extras/mastra.js";
import { AsqavOpenAIAgentsAdapter } from "../src/extras/openai-agents.js";
import { createAsqavExporter } from "../src/extras/vercel-ai.js";
import * as sdk from "../src/index.js";

vi.mock("@langchain/core/callbacks/base", () => ({ BaseCallbackHandler: class {} }));

const CASES = JSON.parse(
  readFileSync(join(__dirname, "../../python/tests/fixtures/sign_outcomes.json"), "utf-8"),
) as {
  failures: string[];
  bytes: Array<{ hex: string; digest: string }>;
  lines: Array<{ unit: string; count: number; kept: number; cut: boolean }>;
};
const RECEIPT = {
  agent_id: "agt_fixture", name: "fixture", public_key: "fixture-public",
  key_id: "fixture-id", algorithm: "ml-dsa-65", capabilities: [],
  created_at: "2026-09-08", signature: "fixture-signature",
  signature_id: "sig_fixture", action_id: "act_fixture",
  timestamp: "2026-09-08", verification_url: "https://fixture.invalid",
};
/** A server error is retried first, so wait for the report itself */
const reports = (count: number) =>
  vi.waitFor(() => expect(warned.length).toBe(count), { timeout: 20_000 });
const BEFORE = ["tool:start", "step:before"];

let agent: sdk.Agent;
let bodies: Array<Record<string, any>>;
let failing: string | undefined;
let warned: string[];

beforeEach(async () => {
  vi.stubEnv("ASQAV_MODE", "");
  sdk._resetForTests();
  bodies = [];
  warned = [];
  failing = undefined;
  vi.spyOn(console, "warn").mockImplementation((text) => void warned.push(String(text)));
  vi.spyOn(globalThis, "fetch").mockImplementation(async (_url, request) => {
    const body = JSON.parse(String(request?.body ?? "{}"));
    bodies.push(body);
    if (failing === undefined || BEFORE.includes(body.action_type)) return Response.json(RECEIPT);
    if (failing === "connection") throw new TypeError("down");
    if (failing === "malformed") return Response.json({});
    return Response.json({ detail: "no" }, { status: failing === "unauthorized" ? 401 : 500 });
  });
  sdk.init({ apiKey: "fixture-key-not-a-credential", baseUrl: "https://stub.invalid/api/v1" });
  agent = await sdk.Agent.create({ name: "fixture" });
  bodies.length = 0;
});
afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllEnvs();
  sdk.clearDetectors();
  sdk._resetForTests();
});

function fail(kind: string): void {
  failing = kind;
  if (kind !== "detector") return;
  sdk.registerDetector({
    name: "gate",
    inspect: (type: string) => ({
      allow: BEFORE.includes(type), confidence: 1, labels: [], detector: "gate", reason: "",
    }),
  });
}

type Body = () => unknown;
const adapters: Array<[string, string, string, string, (body: Body) => Promise<unknown>]> = [
  ["openai-agents", "tool:start", "tool:end", "tool:error", (body) =>
    new AsqavOpenAIAgentsAdapter({ agent })
      .wrapTool({ name: "t", execute: async () => body() }).execute!({}) as Promise<unknown>],
  ["mastra", "step:before", "step:after", "step:error", (body) =>
    new AsqavMastraHook({ agent })
      .wrapTools({ t: { execute: async (_input: unknown) => body() } }).t.execute!({}) as Promise<unknown>],
];
const bare = (): Record<string, unknown> => {
  const value = Object.create(null) as Record<string, unknown>;
  value.self = value;
  return value;
};
const types = () => bodies.map((b) => b.action_type);

describe.each(adapters)("%s", (_name, before, after, error, run) => {
  it.each(CASES.failures.filter((k) => k !== "detector"))("keeps the outcome when signing fails: %s", async (kind) => {
    fail(kind);
    const value = { rows: 3 };
    expect(await run(() => value)).toBe(value);
    const own = new Error("own");
    expect(await run(() => { throw own; }).catch((e) => e)).toBe(own);
    await reports(2);
    expect(types().filter((t) => t === before)).toEqual([before, before]);
    expect(warned.sort()).toEqual(
      [after, error].sort().map((t) => `[asqav] sign failed for ${t}, action not recorded:`),
    );
  });

  it("raises when a detector blocks the outcome", async () => {
    fail("detector");
    const blocked = { name: "DetectorBlockedError" };
    await expect(run(() => 1)).rejects.toMatchObject(blocked);
    await expect(run(() => { throw new Error("own"); })).rejects.toMatchObject(blocked);
    // NEGCTL: with no detector the same calls keep their outcome
    failing = undefined;
    sdk.clearDetectors();
    expect(await run(() => 1)).toBe(1);
  });

  it("keeps and signs an output that has no text form", async () => {
    // NEGCTL: signing works here, so the record is sent and nothing is reported
    const value = bare();
    const got = await run(() => value).catch((e) => `threw ${(e as Error).name}`);
    expect(got).toBe(value);
    await vi.waitFor(() => expect(types()).toEqual([before, after]));
    expect(warned).toEqual([]);
  });

  it("keeps a thrown value that has no text form", async () => {
    const value = bare();
    expect(await run(() => { throw value; }).catch((e) => e === value)).toBe(true);
    await vi.waitFor(() => expect(types()).toEqual([before, error]));
  });
});

type Outcome = (hook: AsqavMastraHook, tools: AsqavOpenAIAgentsAdapter) => unknown;
const err = new Error("own");
const outcomes: Array<[string, Outcome]> = [
  ["mastra after", (hook) => hook.after({ output: 1 })],
  ["mastra onError", (hook) => hook.onError({ error: err })],
  ["mastra afterToolCall", (hook) => hook.toolHooks.afterToolCall!({ toolName: "t", output: 1 } as never)],
  ["mastra afterToolCall error", (hook) => hook.toolHooks.afterToolCall!({ toolName: "t", error: err } as never)],
  ["openai-agents onAgentInput", (_hook, tools) => tools.onAgentInput("in")],
  ["openai-agents onAgentOutput", (_hook, tools) => tools.onAgentOutput("out")],
  ...([
    ["handleChainStart", null, {}], ["handleChainStart", { name: "c" }, {}], ["handleChainEnd", {}],
    ["handleChainError", err], ["handleToolStart", { name: "t" }, "in"], ["handleToolEnd", "out"],
    ["handleToolError", err], ["handleLLMStart", { name: "m" }, ["p"]], ["handleLLMEnd", { generations: [] }],
    ["handleLLMError", err],
  ] as Array<[string, ...unknown[]]>).map(([method, ...args]): [string, Outcome] => [
    `langchain ${method} ${args[0] === null ? "bare" : ""}`,
    async () => ((await AsqavCallbackHandler.create({ agent })) as any)[method](...args),
  ]),
];

describe("an outcome call", () => {
  it.each(outcomes)("rejects when a detector blocks it: %s", async (_name, call) => {
    const run = async () => call(new AsqavMastraHook({ agent }), new AsqavOpenAIAgentsAdapter({ agent }));
    sdk.registerDetector({
      name: "gate",
      inspect: () => ({ allow: false, confidence: 1, labels: [], detector: "gate", reason: "" }),
    });
    await expect(run()).rejects.toMatchObject({ name: "DetectorBlockedError" });
    expect([bodies, warned.length]).toEqual([[], 1]);
    // NEGCTL: with no detector the same call resolves
    sdk.clearDetectors();
    await run();
  });

  it("waits for a slow signer only when a detector is registered", async () => {
    const inspect = () => ({ allow: true, confidence: 1, labels: [], detector: "gate", reason: "" });
    for (const gated of [true, false]) {
      sdk.clearDetectors();
      if (gated) sdk.registerDetector({ name: "gate", inspect });
      let answer!: (response: Response) => void;
      const fetched = vi.mocked(globalThis.fetch).mockClear();
      fetched.mockReturnValue(new Promise((resolve) => { answer = resolve; }));
      let waits = true;
      const signed = Promise.resolve(new AsqavMastraHook({ agent }).after({ output: 1 })).then(() => { waits = false; });
      await vi.waitFor(() => expect(fetched).toHaveBeenCalled());
      // The answer is still open, so one turn of the loop runs all that is due
      await new Promise((resolve) => setImmediate(resolve));
      expect([gated, waits]).toEqual([gated, gated]);
      answer(Response.json(RECEIPT));
      await signed;
    }
  });
});

it("says that a span is not recorded", async () => {
  fail("server");
  createAsqavExporter({ agent }).startSpan("ai.toolCall").end();
  await reports(1);
  expect(warned).toEqual([
    "[asqav/vercel-ai] sign failed for span ai.toolCall, action not recorded:",
  ]);
});

describe("byte results", () => {
  it.each(CASES.bytes)("hashes the bytes themselves (row %#)", async ({ hex, digest }) => {
    const buffer = Buffer.from(hex, "hex");
    const view = new Uint8Array(buffer);
    const entries = vi.spyOn(Object, "entries");
    await agent.sign({ actionType: "a:b", result: buffer });
    await agent.sign({ actionType: "a:b", result: view });
    // The bytes are not walked one by one
    expect(entries.mock.calls.some(([value]) => value === buffer || value === view)).toBe(false);
    await agent.attachResult("sha256:" + "0".repeat(64), new Uint8Array(buffer));
    expect(bodies.map((b) => b.result_digest)).toEqual([digest, digest, digest]);
  });
});

describe("a long server message", () => {
  it.each(CASES.lines)("is cut between characters (row %#)", ({ unit, count, kept, cut }) => {
    const text = unit.repeat(count);
    const line = Array.from(text).slice(0, kept).join("") + (cut ? "..." : "");
    expect(sdk._errorMessage(400, text)).toBe(`HTTP 400: ${line}`);
  });
});
