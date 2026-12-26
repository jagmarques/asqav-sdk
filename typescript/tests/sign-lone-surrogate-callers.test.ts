// Agent.sign refuses text cut inside a character and sends nothing;
// each adapter still hands the tool's own result to the caller
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { AsqavMastraHook } from "../src/extras/mastra.js";
import { AsqavOpenAIAgentsAdapter } from "../src/extras/openai-agents.js";
import { createAsqavExporter } from "../src/extras/vercel-ai.js";
import * as sdk from "../src/index.js";

const LONE = "cut \ud83d";
const FACE = "\ud83d\ude00";
const said = (where: string): string =>
  `action not recorded: ${where} holds a lone surrogate (a character cut in half), ` +
  "which has no UTF-8 form; no receipt was made. Cut text between whole characters.";

let agent: sdk.Agent;
let bodies: Array<Record<string, any>>;

beforeEach(async () => {
  vi.stubEnv("ASQAV_MODE", "");
  sdk._resetForTests();
  bodies = [];
  vi.spyOn(globalThis, "fetch").mockImplementation(async (_url, request) => {
    bodies.push(JSON.parse(String(request?.body ?? "{}")));
    return Response.json({
      agent_id: "agt_fixture", name: "fixture", public_key: "fixture-public",
      key_id: "fixture-id", algorithm: "ml-dsa-65", capabilities: [],
      created_at: "2026-09-08", signature: "fixture-signature",
      signature_id: "sig_fixture", action_id: "act_fixture",
      timestamp: "2026-09-08", verification_url: "https://fixture.invalid",
    });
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

const refused: Array<[string, () => Promise<unknown>]> = [
  ["result", () => agent.sign({ actionType: "a:b", result: LONE })],
  ["result", () => agent.sign({ actionType: "a:b", result: { rows: [LONE] } })],
  ["result", () => agent.attachResult("sha256:" + "0".repeat(64), LONE)],
  ["context", () => agent.sign({ actionType: "a:b", context: { [LONE]: 1 } })],
  ["context", () => agent.sign({ actionType: "a:b", context: { note: LONE }, complianceMode: false })],
  ["actionType", () => agent.sign({ actionType: LONE })],
  ["toolName", () => agent.sign({ actionType: "a:b", toolName: LONE, context: {} })],
];

describe("Agent.sign", () => {
  it.each(refused)("refuses a cut character in %s (row %#)", async (where, run) => {
    const err = await run().then(() => undefined, (e: Error) => e);
    expect([err?.name, bodies.length]).toEqual(["UnsignableTextError", 0]);
    if (where !== "toolName") expect(err?.message).toBe(said(where));
    expect(err).toBeInstanceOf(sdk.AsqavError);
    expect(err).toBeInstanceOf(sdk.UnsignableTextError);
  });

  it("refuses a cut character that a detector adds to the context", async () => {
    // NEGCTL: whole text is signed, and a result it is told not to digest
    await agent.sign({ actionType: "a:b", context: { note: FACE }, result: FACE });
    const resultDigest = sdk.digestResultValue("other");
    await agent.sign({ actionType: "a:b", result: LONE, resultDigest });
    expect(bodies.map((b) => b.result_digest)).toEqual([sdk.digestResultValue(FACE), resultDigest]);
    bodies.length = 0;
    sdk.registerDetector({
      name: "cutter",
      inspect: () => ({ allow: true, confidence: 1, labels: [], detector: "cutter", reason: LONE }),
    });
    const err = await agent.sign({ actionType: "a:b", context: { note: FACE } })
      .then(() => undefined, (e: Error) => e);
    expect([err?.message, bodies.length]).toEqual([said("context"), 0]);
  });
});

describe("adapters", () => {
  it("openai-agents returns the tool's result and reports the lost record", async () => {
    const onError = vi.fn();
    const tool = new AsqavOpenAIAgentsAdapter({ agent, onError })
      .wrapTool({ name: "t", execute: async () => LONE });
    expect(await tool.execute!({})).toBe(LONE);
    await vi.waitFor(() => expect(onError).toHaveBeenCalledTimes(1));
    expect(onError.mock.calls.map(([e, c]) => [e.name, c.actionType]))
      .toEqual([["UnsignableTextError", "tool:end"]]);
    expect(bodies.map((b) => b.action_type)).toEqual(["tool:start"]);
  });

  it("mastra and vercel-ai report the lost record", async () => {
    const onError = vi.fn();
    new AsqavMastraHook({ agent, onError }).after({ stepId: "s", output: LONE });
    createAsqavExporter({ agent, onError })
      .startSpan("ai.toolCall", { attributes: { out: LONE } }).end();
    await vi.waitFor(() => expect(onError).toHaveBeenCalledTimes(2));
    expect(onError.mock.calls.map(([e]) => e.name))
      .toEqual(["UnsignableTextError", "UnsignableTextError"]);
    expect(bodies).toEqual([]);
  });
});

describe("a preview the SDK shortens itself", () => {
  const long = "x".repeat(199) + FACE + "tail";
  it("does not block a tool whose input has a whole character at the cut", async () => {
    const onError = vi.fn();
    const execute = vi.fn(async () => long);
    const tool = new AsqavOpenAIAgentsAdapter({ agent, onError })
      .wrapTool({ name: "t", invoke: execute });
    const out = await Promise.resolve(tool.invoke!({}, long)).catch((e: Error) => e.name);
    await vi.waitFor(() => expect(bodies).toHaveLength(2));
    expect(out).toBe(long);
    expect(onError).not.toHaveBeenCalled();
    expect(bodies.map((b) => b.context.input_preview ?? b.context.output_preview))
      .toEqual(["x".repeat(199), "x".repeat(199)]);
    // A character that ends at the cut is kept
    bodies.length = 0;
    const hook = new AsqavMastraHook({ agent });
    for (const n of [198, 200]) hook.after({ stepId: "s", output: "x".repeat(n) + FACE + "tail" });
    await vi.waitFor(() => expect(bodies).toHaveLength(2));
    expect(bodies.map((b) => b.context.output_preview))
      .toEqual(["x".repeat(198) + FACE, "x".repeat(200)]);
  });
});
