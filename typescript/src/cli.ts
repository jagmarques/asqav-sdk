#!/usr/bin/env node
/**
 * asqav CLI for TypeScript / Node, mirroring the Python `asqav` CLI surface. Every command works on the
 * free tier; the server is the source of truth for what a given key may do.
 */

import { createHash, randomUUID } from "node:crypto";
import fs from "node:fs";
import readline from "node:readline";
import {
  _anchorState,
  _signatureValid,
  Agent,
  APIError,
  BudgetTracker,
  canonicalize,
  generateKeypair,
  govern,
  init,
  listSessions,
  request,
  signMessage,
  verifyChain,
  verifyMessage,
  verifySignature,
  type LocalSigningAlgorithm,
  type SignatureResponse,
  type VerificationDetail,
} from "./index.js";
import {
  credentialsPath,
  loadCredentials,
  resolveApiBase,
  resolveApiKey,
  saveCredentials,
} from "./credentials.js";
import { SDK_VERSION, userAgentHeaders } from "./userAgent.js";
import { isAllowedServiceUrl, isSameOrigin, pathSegment } from "./httpSafety.js";
import { SELF_CONSISTENT_LABEL, verifyAuditPackOffline, type PackReport } from "./auditPackOffline.js";
import { parseJsonStrict } from "./verifier/canonical.js";

export const CLI_VERSION = SDK_VERSION;

function die(msg: string, code = 1): never {
  process.stderr.write(`${msg}\n`);
  process.exit(code);
}

function ensureApiKey(): void {
  const apiKey = resolveApiKey();
  if (!apiKey) {
    die("Error: API key required. Run `asqav login` or set ASQAV_API_KEY.");
  }
  init({ apiKey });
}

function parseFlag(args: string[], name: string): string | undefined {
  for (let i = 0; i < args.length; i++) {
    if (args[i] === `--${name}`) return args[i + 1];
    const prefix = `--${name}=`;
    if (args[i]?.startsWith(prefix)) return args[i].slice(prefix.length);
  }
  return undefined;
}

function hasFlag(args: string[], name: string): boolean {
  return args.includes(`--${name}`);
}

const BOOLEAN_FLAGS = new Set([
  "all", "compact", "demo", "disable", "dry-run", "enable", "fail-closed", "force",
  "help", "json", "local", "no-color", "no-compliance-mode", "no-only-compliance",
  "offline", "pretty", "quiet", "raw", "strict", "verbose", "verify", "version",
  "write", "y", "yes",
]);

/** Extract positional args, skipping flags and value-flag operands. */
export function positional(args: string[]): string[] {
  const out: string[] = [];
  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    if (a === undefined) continue;
    if (a === "--") {
      for (let j = i + 1; j < args.length; j++) {
        if (args[j] !== undefined) out.push(args[j]!);
      }
      break;
    }
    if (a.startsWith("--")) {
      if (!a.includes("=") && !BOOLEAN_FLAGS.has(a.slice(2))) i++;
      continue;
    }
    out.push(a);
  }
  return out;
}

// === Commands ===

const ANCHOR_TEXT: Record<string, string> = {
  pending: "pending (normal for a fresh receipt; run verify again later)",
  unknown: "not reported",
};

export const NOT_PROVEN = [
  "Completeness of the record set: a verifier sees only the receipts presented to it.",
  "Honesty of the operator's inputs: a valid signature proves the record was signed, not that its contents are true.",
] as const;

async function cmdVerify(args: string[]): Promise<void> {
  const [sigId] = positional(args);
  if (!sigId) die("Usage: asqav verify <signature_id> [--output text|json]");
  const output = parseFlag(args, "output") ?? "text";
  // Verify is public, but `request` short-circuits on missing config; init with any key.
  init({ apiKey: resolveApiKey() ?? "anon" });
  let r: Awaited<ReturnType<typeof verifySignature>>;
  try {
    r = await verifySignature(sigId);
  } catch (err) {
    if (err instanceof APIError && err.statusCode === 404) {
      die(`Signature not found: ${sigId}`);
    }
    die(`Error: ${(err as Error).message}`);
  }
  if (output === "json") {
    const extra = {
      signatureValid: _signatureValid(r),
      anchor: _anchorState(r.verificationDetail),
      not_proven: NOT_PROVEN,
    };
    process.stdout.write(`${JSON.stringify({ ...r, ...extra }, null, 2)}\n`);
  } else {
    printVerifyText(r);
  }
  // A server rejection exits non-zero; a pending anchor alone does not
  if (!_signatureValid(r)) process.exit(1);
}

function verifyStatus(r: Awaited<ReturnType<typeof verifySignature>>): string {
  if (_signatureValid(r)) return "valid";
  const label = r.verificationDetail?.validationLabel;
  return label ? `invalid (${label})` : "invalid";
}

function printVerifyDetail(d: VerificationDetail): void {
  process.stdout.write(`Validation: ${d.validationLabel}\n`);
  process.stdout.write(`Key binding: ${d.signerKeyMatch ? "matches" : "changed"}\n`);
  process.stdout.write(`Algorithm: ${d.algorithmMatch ? "matches" : "mismatch"}\n`);
  if (d.chainValid !== undefined) {
    process.stdout.write(`Chain valid: ${d.chainValid}\n`);
    process.stdout.write(`Chain link: ${d.chainValid ? "valid" : "invalid"}\n`);
  }
  if (d.anchorStatusOts !== undefined) {
    process.stdout.write(`Anchor (OTS): ${d.anchorStatusOts} (Bitcoin)\n`);
  }
  if (d.anchorStatusRfc3161 !== undefined) {
    process.stdout.write(`Anchor (RFC 3161): ${d.anchorStatusRfc3161} (TSA)\n`);
  }
  if (d.signedAtSkewSeconds !== undefined) {
    process.stdout.write(`signed_at skew: ${d.signedAtSkewSeconds}s\n`);
  }
  if (d.missingFields && d.missingFields.length > 0) {
    process.stdout.write(`Missing fields: ${d.missingFields.join(", ")}\n`);
  }
}

function printVerifyText(r: Awaited<ReturnType<typeof verifySignature>>): void {
  const anchor = _anchorState(r.verificationDetail);
  process.stdout.write(`Signature: ${verifyStatus(r)}\n`);
  process.stdout.write(`Anchor: ${ANCHOR_TEXT[anchor] ?? anchor}\n`);
  if (r.agentId) process.stdout.write(`Agent: ${r.agentName ?? "?"} (${r.agentId})\n`);
  if (r.actionType) process.stdout.write(`Action: ${r.actionType}\n`);
  process.stdout.write(`Algorithm: ${r.algorithm}\n`);
  if (r.verificationDetail) printVerifyDetail(r.verificationDetail);
  process.stdout.write("Not proven by this receipt:\n");
  for (const line of NOT_PROVEN) process.stdout.write(`  ${line}\n`);
}

type AgentRow = { name?: string; agent_id?: string; algorithm?: string };

/** Rows of an agents answer; any other shape is an error, not no agents. */
function agentRows(data: unknown): AgentRow[] {
  const rows = Array.isArray(data) ? data : (data as { agents?: unknown } | null | undefined)?.agents;
  if (!Array.isArray(rows)) die("Error: response holds no list of agents");
  return rows;
}

async function cmdAgentsList(): Promise<void> {
  ensureApiKey();
  try {
    const data = await request<unknown>("GET", "/agents");
    const list = agentRows(data);
    if (list.length === 0) {
      process.stdout.write("No agents found.\n");
      return;
    }
    for (const a of list) {
      process.stdout.write(`  ${a.name ?? "unknown"} (${a.agent_id ?? "unknown"}) [${a.algorithm ?? "unknown"}]\n`);
    }
  } catch (err) {
    die(`Error: ${(err as Error).message}`);
  }
}

async function cmdAgentsCreate(args: string[]): Promise<void> {
  const [name] = positional(args);
  if (!name) die("Usage: asqav agents create <name>");
  ensureApiKey();
  try {
    const a = await Agent.create({ name });
    process.stdout.write(`Agent created: ${a.name} (${a.agentId})\n`);
    process.stdout.write(`Algorithm: ${a.algorithm}\n`);
    process.stdout.write(`Key ID: ${a.keyId}\n`);
  } catch (err) {
    die(`Error: ${(err as Error).message}`);
  }
}

async function cmdAgentRevoke(args: string[]): Promise<void> {
  const [agentId] = positional(args);
  const reason = parseFlag(args, "reason") ?? "manual";
  if (!agentId) die("Usage: asqav agents revoke <agent_id> [--reason X]");
  ensureApiKey();
  try {
    const agent = await Agent.get(agentId);
    await agent.revoke({ reason });
    process.stdout.write(`Revoked ${agentId}\n`);
  } catch (err) {
    die(`Error: ${(err as Error).message}`);
  }
}

async function cmdSessionsList(args: string[]): Promise<void> {
  ensureApiKey();
  const limit = parseFlag(args, "limit");
  const status = parseFlag(args, "status");
  const agentId = parseFlag(args, "agent");
  const sessions = await listSessions({
    limit: limit ? Number(limit) : undefined,
    status,
    agentId,
  });
  if (sessions.length === 0) {
    process.stdout.write("No sessions found.\n");
    return;
  }
  for (const s of sessions) {
    process.stdout.write(`  ${s.sessionId}  agent=${s.agentId}  status=${s.status}  started=${s.startedAt}\n`);
  }
}

async function cmdSessionsEnd(args: string[]): Promise<void> {
  const [sessionId] = positional(args);
  const status = parseFlag(args, "status") ?? "completed";
  if (!sessionId) die("Usage: asqav sessions end <session_id> [--status completed]");
  ensureApiKey();
  try {
    await request("PATCH", `/sessions/${pathSegment(sessionId)}`, { status });
    process.stdout.write(`Session ${sessionId} -> ${status}\n`);
  } catch (err) {
    die(`Error: ${(err as Error).message}`);
  }
}

async function cmdReplay(args: string[]): Promise<void> {
  const [agentId, sessionId] = positional(args);
  if (!agentId || !sessionId) {
    die("Usage: asqav replay <agent_id> <session_id> [--json]");
  }
  ensureApiKey();
  try {
    const data = await request<{ steps?: unknown[]; chain_integrity?: boolean }>(
      "GET",
      `/agents/${pathSegment(agentId)}/sessions/${pathSegment(sessionId)}/replay`,
    );
    if (hasFlag(args, "json")) {
      process.stdout.write(`${JSON.stringify(data, null, 2)}\n`);
    } else {
      const steps = Array.isArray(data.steps) ? data.steps.length : 0;
      process.stdout.write(`Steps: ${steps}\n`);
      process.stdout.write(`Chain integrity: ${data.chain_integrity ? "ok" : "FAILED"}\n`);
    }
    if (data.chain_integrity === false) process.exit(1);
  } catch (err) {
    die(`Error: ${(err as Error).message}`);
  }
}

async function cmdPreflight(args: string[]): Promise<void> {
  const [agentId, actionType] = positional(args);
  if (!agentId || !actionType) {
    die("Usage: asqav preflight <agent_id> <action_type> [--json]");
  }
  ensureApiKey();
  try {
    const agent = await Agent.get(agentId);
    const r = await agent.preflight(actionType);
    if (hasFlag(args, "json")) {
      process.stdout.write(`${JSON.stringify(r, null, 2)}\n`);
    } else {
      process.stdout.write(`${r.cleared ? "CLEARED" : "BLOCKED"}  ${r.explanation}\n`);
      for (const reason of r.reasons) process.stdout.write(`  - ${reason}\n`);
    }
    if (!r.cleared) process.exit(1);
  } catch (err) {
    die(`Error: ${(err as Error).message}`);
  }
}

async function cmdBudgetCheck(args: string[]): Promise<void> {
  const agentId = parseFlag(args, "agent-id");
  const limit = Number(parseFlag(args, "limit"));
  const estimated = Number(parseFlag(args, "estimated-cost"));
  const currentSpend = Number(parseFlag(args, "current-spend") ?? "0");
  const currency = parseFlag(args, "currency") ?? "USD";
  if (!agentId || !Number.isFinite(limit) || !Number.isFinite(estimated)) {
    die("Usage: asqav budget check --agent-id <id> --limit N --estimated-cost N [--current-spend N] [--currency USD]");
  }
  ensureApiKey();
  const agent = await Agent.get(agentId);
  const tracker = new BudgetTracker({ agent, limit, currency });
  // Apply existing spend by recording a synthetic priming amount in memory only.
  // The CLI doesn't sign anything during 'check'; this matches the Python parity.
  (tracker as unknown as { spend: number }).spend = currentSpend;
  const r = tracker.check(estimated);
  if (hasFlag(args, "json")) {
    process.stdout.write(`${JSON.stringify(r, null, 2)}\n`);
  } else {
    process.stdout.write(`${r.allowed ? "ALLOWED" : "DENIED"}  remaining=${r.remaining.toFixed(4)} ${currency}\n`);
    if (r.reason) process.stdout.write(`  reason: ${r.reason}\n`);
  }
  if (!r.allowed) process.exit(1);
}

async function cmdBudgetRecord(args: string[]): Promise<void> {
  const agentId = parseFlag(args, "agent-id");
  const action = parseFlag(args, "action");
  const limit = Number(parseFlag(args, "limit"));
  const cost = Number(parseFlag(args, "actual-cost"));
  const currentSpend = Number(parseFlag(args, "current-spend") ?? "0");
  const currency = parseFlag(args, "currency") ?? "USD";
  if (!agentId || !action || !Number.isFinite(limit) || !Number.isFinite(cost)) {
    die("Usage: asqav budget record --agent-id <id> --action <type> --actual-cost N --limit N [--current-spend N] [--currency USD]");
  }
  ensureApiKey();
  try {
    const agent = await Agent.get(agentId);
    const tracker = new BudgetTracker({ agent, limit, currency });
    (tracker as unknown as { spend: number }).spend = currentSpend;
    const sig = await tracker.record(action, cost);
    process.stdout.write(`signature_id: ${sig.signatureId}\n`);
    process.stdout.write(`action_id:    ${sig.actionId}\n`);
    process.stdout.write(`verify_url:   ${sig.verificationUrl}\n`);
  } catch (err) {
    die(`Error: ${(err as Error).message}`);
  }
}

async function cmdApprove(args: string[]): Promise<void> {
  const [sessionId, entityId] = positional(args);
  if (!sessionId || !entityId) {
    die("Usage: asqav approve <session_id> <entity_id> [--json]");
  }
  ensureApiKey();
  try {
    const data = await request<unknown>(
      "POST",
      `/sessions/${pathSegment(sessionId)}/approve`,
      { entity_id: entityId },
    );
    if (hasFlag(args, "json")) {
      process.stdout.write(`${JSON.stringify(data, null, 2)}\n`);
    } else {
      const d = data as { signatures_collected?: number; approvals_required?: number; status?: string };
      process.stdout.write(`approvals: ${d.signatures_collected ?? "?"}/${d.approvals_required ?? "?"}\n`);
      process.stdout.write(`status:    ${d.status ?? "?"}\n`);
    }
  } catch (err) {
    die(`Error: ${(err as Error).message}`);
  }
}

async function cmdComplianceFrameworks(): Promise<void> {
  const frameworks: Array<[string, string]> = [
    ["eu_ai_act", "EU AI Act (Articles 12, 26 and 50 declarations)"],
    ["dora", "DORA, Article 17"],
    ["nydfs_500", "NYDFS Part 500"],
    ["colorado_ai", "Colorado ADMT Act (SB 26-189)"],
    ["texas_traiga", "Texas TRAIGA HB 149"],
    ["nist_ai_rmf", "NIST AI RMF"],
    ["circia", "CIRCIA Covered Cyber Incident"],
    ["hipaa_security", "HIPAA Security Rule 164.312(b)"],
    ["sec_17a4a", "SEC 17 CFR 240.17a-4(a) - 6 year"],
    ["sec_17a4b", "SEC 17 CFR 240.17a-4(b) - 3 year"],
  ];
  for (const [k, name] of frameworks) {
    process.stdout.write(`${k}\t${name}\n`);
  }
}

async function cmdComplianceExport(args: string[]): Promise<void> {
  const session = parseFlag(args, "session");
  const framework = parseFlag(args, "framework") ?? "eu_ai_act";
  const output = parseFlag(args, "output");
  if (!session || !output) {
    die("Usage: asqav compliance export --session <id> --output <path> [--framework eu_ai_act]");
  }
  ensureApiKey();
  try {
    const data = await request<unknown>(
      "GET",
      `/export/compliance-bundle?session_id=${encodeURIComponent(session)}&framework=${encodeURIComponent(framework)}`,
    );
    const fs = await import("node:fs/promises");
    await fs.writeFile(output, `${JSON.stringify(data, null, 2)}\n`, "utf8");
    const d = data as { receipt_count?: number; merkle_root?: string };
    process.stdout.write(`wrote ${d.receipt_count ?? "?"} receipts to ${output}\n`);
    if (d.merkle_root) process.stdout.write(`merkle_root: ${d.merkle_root}\n`);
  } catch (err) {
    die(`Error: ${(err as Error).message}`);
  }
}

// === IETF Compliance Receipts profile commands ===

async function readJsonInput(value: string): Promise<unknown> {
  if (value === "-") {
    const chunks: Buffer[] = [];
    for await (const chunk of process.stdin) {
      chunks.push(typeof chunk === "string" ? Buffer.from(chunk) : (chunk as Buffer));
    }
    // Strict ingest (419): a duplicated member name is a terminal parse failure.
    return parseJsonStrict(Buffer.concat(chunks).toString("utf8"));
  }
  const fs = await import("node:fs/promises");
  const text = await fs.readFile(value, "utf8");
  return parseJsonStrict(text);
}

/** Parsed shape of `asqav sign` flags; bundles raw strings without
 * applying any type casts (those happen in `buildSignCallArgs`). */
interface SignCliFlags {
  agentId: string | undefined;
  actionType: string | undefined;
  complianceMode: boolean;
  actionRef: string | undefined;
  actionJson: string | undefined;
  actionId: string | undefined;
  sandboxState: string | undefined;
  iterationId: string | undefined;
  riskClass: string | undefined;
  incidentClass: string | undefined;
  issuerId: string | undefined;
  receiptType: string;
  reason: string | undefined;
  policyDecision: string;
  sessionId: string | undefined;
  validSecondsStr: string | undefined;
  policyArtefactPath: string | undefined;
  output: string;
}

/** Resolve `--decision` (allow|deny|rate_limit) into a policy_decision
 * token; `--decision` wins over `--policy-decision`. Defaults to permit. */
function resolvePolicyDecision(args: string[]): string {
  const decisionFlag = parseFlag(args, "decision");
  const decisionMap: Record<string, string> = {
    allow: "permit",
    deny: "deny",
    rate_limit: "rate_limit",
  };
  const fromDecision = decisionFlag !== undefined ? decisionMap[decisionFlag] : undefined;
  return fromDecision ?? parseFlag(args, "policy-decision") ?? "permit";
}

/** Pull every `asqav sign` flag into a strongly-typed bag. No
 * validation, no fs reads, no type narrowing yet. */
function parseSignFlags(args: string[]): SignCliFlags {
  return {
    agentId: parseFlag(args, "agent-id"),
    actionType: parseFlag(args, "action-type"),
    complianceMode: !hasFlag(args, "no-compliance-mode"),
    actionRef: parseFlag(args, "action-ref"),
    actionJson: parseFlag(args, "action-json"),
    actionId: parseFlag(args, "action-id"),
    sandboxState: parseFlag(args, "sandbox-state"),
    iterationId: parseFlag(args, "iteration-id"),
    riskClass: parseFlag(args, "risk-class"),
    incidentClass: parseFlag(args, "incident-class"),
    issuerId: parseFlag(args, "issuer-id"),
    receiptType: parseFlag(args, "receipt-type") ?? "protectmcp:decision",
    reason: parseFlag(args, "reason"),
    policyDecision: resolvePolicyDecision(args),
    sessionId: parseFlag(args, "session-id"),
    validSecondsStr: parseFlag(args, "valid-seconds"),
    policyArtefactPath: parseFlag(args, "policy-artefact"),
    output: parseFlag(args, "output") ?? "text",
  };
}

/** Pre-flight validation that exits the process on a usage error. */
function validateSignFlags(flags: SignCliFlags): void {
  if (!flags.agentId || !flags.actionType) {
    die("Usage: asqav sign --agent-id ID --action-type T [--no-compliance-mode] [--action-json PATH]");
  }
  if (
    (flags.policyDecision === "deny" || flags.policyDecision === "rate_limit")
    && !flags.reason
  ) {
    die("Error: --reason is required when --policy-decision is deny or rate_limit.");
  }
}

/**
 * Assemble the call-time `context` map: the optional JSON file, the optional policy artefact under a
 * sentinel key, and the `_action_id` sentinel when supplied.
 */
async function loadSignContext(
  flags: SignCliFlags,
): Promise<Record<string, unknown> | undefined> {
  let context: Record<string, unknown> | undefined;
  if (flags.actionJson) {
    try {
      context = (await readJsonInput(flags.actionJson)) as Record<string, unknown>;
    } catch (err) {
      die(`Error reading action JSON: ${(err as Error).message}`);
    }
  }
  if (flags.policyArtefactPath) {
    try {
      const artefact = await readJsonInput(flags.policyArtefactPath);
      context = { ...(context ?? {}), _policy_artefact: artefact };
    } catch (err) {
      die(`Error reading policy artefact: ${(err as Error).message}`);
    }
  }
  if (flags.actionId) {
    context = { ...(context ?? {}), _action_id: flags.actionId };
  }
  return context;
}

/** Project the CLI-shape flags into the SDK's `SignOptions` shape with
 * the narrow casts the SDK accepts. Pure: no IO. */
function buildSignCallOptions(
  flags: SignCliFlags,
  context: Record<string, unknown> | undefined,
): Parameters<Agent["sign"]>[0] {
  return {
    actionType: flags.actionType as string,
    context,
    complianceMode: flags.complianceMode,
    actionRef: flags.actionRef,
    sandboxState: flags.sandboxState as
      | "enabled"
      | "disabled"
      | "unavailable"
      | undefined,
    iterationId: flags.iterationId,
    riskClass: flags.riskClass as
      | "low"
      | "medium"
      | "high"
      | "unknown"
      | undefined,
    incidentClass: flags.incidentClass,
    issuerId: flags.issuerId,
    receiptType: flags.receiptType as
      | "protectmcp:decision"
      | "protectmcp:restraint"
      | "protectmcp:lifecycle",
    reason: flags.reason,
    policyDecision: flags.policyDecision as "permit" | "deny" | "rate_limit",
    validSeconds: flags.validSecondsStr ? Number(flags.validSecondsStr) : undefined,
  };
}

/** Print the human-readable sign output. JSON output is handled by the
 * caller because it is a single line. */
function printSignTextOutput(sig: SignatureResponse): void {
  process.stdout.write(`signature_id: ${sig.signatureId}\n`);
  process.stdout.write(`action_id:    ${sig.actionId}\n`);
  process.stdout.write(`algorithm:    ${sig.algorithm ?? "?"}\n`);
  process.stdout.write(`signed_at:    ${sig.timestamp}\n`);
  if (sig.policyDigest) process.stdout.write(`policy_digest: ${sig.policyDigest}\n`);
  if (sig.complianceMode) printSignComplianceFields(sig);
  process.stdout.write(`verify_url:   ${sig.verificationUrl}\n`);
}

/** Print the IETF Compliance Receipts profile fields. Split out so
 * `printSignTextOutput` stays a flat decision tree. */
function printSignComplianceFields(sig: SignatureResponse): void {
  process.stdout.write(`compliance_mode: true\n`);
  if (sig.receiptType) process.stdout.write(`receipt_type:  ${sig.receiptType}\n`);
  if (sig.actionRef) process.stdout.write(`action_ref:    ${sig.actionRef}\n`);
  if (sig.previousReceiptHash) {
    process.stdout.write(`previous_receipt_hash: ${sig.previousReceiptHash}\n`);
  }
  if (sig.decision) {
    process.stdout.write(`decision:      ${sig.decision}\n`);
  }
}

async function cmdSign(args: string[]): Promise<void> {
  const flags = parseSignFlags(args);
  validateSignFlags(flags);

  ensureApiKey();
  const context = await loadSignContext(flags);

  try {
    const agent = await Agent.get(flags.agentId as string);
    if (flags.sessionId) {
      // Internal field used by buildSignBody when the session is bound.
      (agent as unknown as { sessionId: string }).sessionId = flags.sessionId;
    }
    const sig = await agent.sign(buildSignCallOptions(flags, context));
    if (flags.output === "json") {
      process.stdout.write(`${JSON.stringify(sig, null, 2)}\n`);
      return;
    }
    printSignTextOutput(sig);
  } catch (err) {
    die(`Error signing: ${(err as Error).message}`);
  }
}

async function cmdAuditPackExport(args: string[]): Promise<void> {
  const start = parseFlag(args, "start");
  const end = parseFlag(args, "end");
  const outputFile = parseFlag(args, "output-file");
  const organizationId = parseFlag(args, "organization-id");
  const onlyCompliance = !hasFlag(args, "no-only-compliance");
  if (!start || !end || !outputFile) {
    die("Usage: asqav audit-pack export --start ISO --end ISO --output-file PATH [--organization-id ID] [--no-only-compliance]");
  }
  ensureApiKey();
  try {
    const body: Record<string, unknown> = { start, end, only_compliance: onlyCompliance };
    if (organizationId) body.organization_id = organizationId;
    const bundle = await request<{
      receipt_count?: number;
      bundle_digest?: string;
      bundle_signature_algorithm?: string;
    }>("POST", "/audit-pack/export", body);
    const fs = await import("node:fs/promises");
    await fs.writeFile(outputFile, `${JSON.stringify(bundle, null, 2)}\n`, "utf8");
    process.stdout.write(`wrote ${bundle.receipt_count ?? "?"} receipts to ${outputFile}\n`);
    if (bundle.bundle_digest) process.stdout.write(`bundle_digest: ${bundle.bundle_digest}\n`);
    if (bundle.bundle_signature_algorithm) {
      process.stdout.write(`algorithm:     ${bundle.bundle_signature_algorithm}\n`);
    }
  } catch (err) {
    die(`Error exporting audit pack: ${(err as Error).message}`);
  }
}

const OFFLINE_MARKS: Record<string, string> = { verified: "  ok", not_verifiable_offline: "skip", invalid: "FAIL" };

function printOfflineReport(report: PackReport): void {
  const w = (line: string): void => void process.stdout.write(`${line}\n`);
  const { summary } = report;
  const headline = report.status === "self_consistent" ? SELF_CONSISTENT_LABEL : report.status.replace(/_/g, " ");
  w("Asqav Audit Pack offline verification");
  w(`  keys:    ${report.trust.keys} (${report.trust.key_count} keys)`);
  if (report.bundle.key_thumbprint) w(`  bundle key: ${report.bundle.key_thumbprint}`);
  if (!report.trust.anchored) w("  trust:   the keys and any TSA material are self-asserted by the pack; pass --jwks");
  if (report.trust.tsa_carried_not_trusted > 0) w("  tsa:     TSA entries carried in the pack are not used as roots");
  w(`  [${OFFLINE_MARKS[report.bundle.status]}] bundle   ${report.bundle.reason}`);
  for (const r of report.receipts) {
    const detail = r.reasons.length > 0 ? `: ${r.reasons.join("; ")}` : "";
    w(`  [${OFFLINE_MARKS[r.status]}] ${String(r.signature_id ?? "?")}  ${r.status.replace(/_/g, " ")}${detail}`);
    const checked = (["signature", "chain"] as const).filter((k) => r[k]).map((k) => `${k}: ${r[k]}`);
    for (const line of [...checked, ...r.notes.map((n) => `info: ${n}`)]) w(`         ${line}`);
  }
  w(
    `\n  => ${headline}: ${summary.verified}/${summary.total} verified, ` +
      `${summary.not_verifiable_offline} not verifiable offline, ${summary.invalid} invalid`,
  );
}

async function cmdAuditPackVerifyOffline(args: string[]): Promise<void> {
  const rest = args.filter((a) => a !== "--offline");
  const [packPath] = positional(rest);
  if (!packPath) die("Usage: asqav audit-pack verify --offline <pack.json> [--jwks FILE] [--output text|json]");
  const jwksPath = parseFlag(rest, "jwks");
  let report: PackReport;
  try {
    const fsp = await import("node:fs/promises");
    const packText = await fsp.readFile(packPath, "utf8");
    const jwksText = jwksPath ? await fsp.readFile(jwksPath, "utf8") : undefined;
    report = verifyAuditPackOffline(packText, jwksText);
  } catch (err) {
    die(`Error reading input: ${(err as Error).message}`);
  }
  if ((parseFlag(rest, "output") ?? "text") === "json") {
    process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
  } else {
    printOfflineReport(report);
  }
  process.exit(report.exit_code);
}

async function cmdAuditPackVerify(args: string[]): Promise<void> {
  if (hasFlag(args, "offline")) return cmdAuditPackVerifyOffline(args);
  const [bundlePath] = positional(args);
  if (!bundlePath) {
    die("Usage: asqav audit-pack verify <bundle.json|-> [--output text|json]");
  }
  const output = parseFlag(args, "output") ?? "text";
  let bundle: unknown;
  try {
    let raw: string;
    if (bundlePath === "-") {
      const chunks: Buffer[] = [];
      for await (const chunk of process.stdin) chunks.push(chunk as Buffer);
      raw = Buffer.concat(chunks).toString("utf8");
    } else {
      const fs = await import("node:fs/promises");
      raw = await fs.readFile(bundlePath, "utf8");
    }
    // Strict ingest (419): a duplicated member name is a terminal parse failure.
    bundle = parseJsonStrict(raw);
  } catch (err) {
    die(`Error reading bundle: ${(err as Error).message}`);
  }
  ensureApiKey();
  try {
    const report = await request<{
      bundle_signature_valid?: boolean;
      bundle_digest?: string;
      receipt_count?: number;
      report_signature_algorithm?: string;
      regimes_summary?: Record<string, number>;
      per_receipt?: Array<{ record_id?: string; signature_valid?: boolean }>;
    }>("POST", "/audit-pack/verify", { bundle });
    const sigValid = report.bundle_signature_valid === true;
    if (output === "json") {
      process.stdout.write(`${JSON.stringify(report, null, 2)}\n`);
    } else {
      process.stdout.write(`bundle signature: ${sigValid ? "VALID" : "INVALID"}\n`);
      process.stdout.write(`bundle_digest:  ${report.bundle_digest ?? "?"}\n`);
      process.stdout.write(`receipt_count:  ${report.receipt_count ?? "?"}\n`);
      process.stdout.write(`report_signed:  ${report.report_signature_algorithm ?? "?"}\n`);
      const regimes = report.regimes_summary ?? {};
      const regimeKeys = Object.keys(regimes).sort();
      if (regimeKeys.length > 0) {
        process.stdout.write(
          `regimes:        ${regimeKeys.map((k) => `${k}=${regimes[k]}`).join(", ")}\n`,
        );
      }
      const bad = (report.per_receipt ?? []).filter((r) => r.signature_valid !== true);
      if (bad.length > 0) {
        process.stdout.write(`failed receipts: ${bad.length}\n`);
        for (const r of bad.slice(0, 10)) {
          process.stdout.write(`  - ${r.record_id ?? "?"}\n`);
        }
      }
    }
    if (!sigValid) process.exit(1);
  } catch (err) {
    die(`Error verifying audit pack: ${(err as Error).message}`);
  }
}

async function cmdAuditPackPolicy(args: string[]): Promise<void> {
  let [digest] = positional(args);
  if (!digest) die("Usage: asqav audit-pack policy <sha256:hex>");
  if (!digest.startsWith("sha256:")) {
    if (/^[0-9a-fA-F]{64}$/.test(digest)) {
      digest = `sha256:${digest.toLowerCase()}`;
    } else {
      die("Error: digest must be sha256:<64-hex> or a bare 64-hex string.");
    }
  }
  const output = parseFlag(args, "output") ?? "json";
  ensureApiKey();
  try {
    const data = await request<unknown>("GET", `/audit-pack/policy/${digest}`);
    if (output === "text") {
      const d = data as {
        digest?: string;
        organization_id?: string;
        agent_id?: string;
        action_type?: string;
        created_at?: string;
        artefact?: unknown;
      };
      process.stdout.write(`digest:          ${d.digest ?? "?"}\n`);
      process.stdout.write(`organization_id: ${d.organization_id ?? "?"}\n`);
      process.stdout.write(`agent_id:        ${d.agent_id ?? "?"}\n`);
      process.stdout.write(`action_type:     ${d.action_type ?? "?"}\n`);
      process.stdout.write(`created_at:      ${d.created_at ?? "?"}\n`);
      process.stdout.write(`--- artefact ---\n${JSON.stringify(d.artefact ?? {}, null, 2)}\n`);
    } else {
      process.stdout.write(`${JSON.stringify(data, null, 2)}\n`);
    }
  } catch (err) {
    die(`Error fetching artefact: ${(err as Error).message}`);
  }
}

async function cmdPayloadsErase(args: string[]): Promise<void> {
  const [signatureId] = positional(args);
  if (!signatureId) die("Usage: asqav payloads erase <signature_id> [--yes]");
  if (!hasFlag(args, "yes") && !hasFlag(args, "y")) {
    die("Refusing to erase without --yes. Erasure is idempotent but cannot be undone.");
  }
  ensureApiKey();
  try {
    await request("DELETE", `/signatures/payloads/${pathSegment(signatureId)}`);
    process.stdout.write(`Payload erased for ${signatureId}.\n`);
    process.stdout.write(`Tombstone written; signature remains cryptographically verifiable.\n`);
  } catch (err) {
    die(`Error erasing payload: ${(err as Error).message}`);
  }
}

async function cmdOrgSetComplianceStrict(args: string[]): Promise<void> {
  const [orgId] = positional(args);
  if (!orgId) die("Usage: asqav org set-compliance-strict <org_id> --enable|--disable");
  const enable = hasFlag(args, "enable");
  const disable = hasFlag(args, "disable");
  if (enable === disable) {
    die("Error: pass exactly one of --enable or --disable.");
  }
  ensureApiKey();
  try {
    const out = await request<{ compliance_mode_strict?: boolean }>(
      "PATCH",
      `/orgs/${pathSegment(orgId)}`,
      { compliance_mode_strict: enable },
    );
    const state = enable ? "enabled" : "disabled";
    process.stdout.write(`compliance_mode_strict ${state} for org ${orgId}.\n`);
    if (out && typeof out.compliance_mode_strict === "boolean") {
      process.stdout.write(
        `server confirms: compliance_mode_strict=${out.compliance_mode_strict}\n`,
      );
    }
  } catch (err) {
    die(`Error updating organization: ${(err as Error).message}`);
  }
}

/**
 * Call an admin/owner route that authenticates with a dashboard JWT read from ASQAV_SESSION_TOKEN, not
 * the X-API-Key an agent key carries.
 */
async function sessionRequest(
  method: string,
  path: string,
  body: Record<string, unknown> = {},
): Promise<unknown> {
  const token = process.env.ASQAV_SESSION_TOKEN;
  if (!token) {
    die(
      "Error: ASQAV_SESSION_TOKEN env var is required. This route is admin/owner-scoped " +
        "and needs a dashboard session token (JWT), not an agent API key.",
    );
  }
  const baseUrl = resolveApiBase();
  if (!isAllowedServiceUrl(baseUrl)) {
    die(`Error: API base URL must use https (http allowed only for loopback): ${baseUrl}`);
  }
  const url = `${baseUrl.replace(/\/+$/, "")}${path}`;
  let response: Response;
  try {
    response = await fetch(url, {
      method,
      headers: {
        Authorization: `Bearer ${token}`,
        "Content-Type": "application/json",
        ...userAgentHeaders(),
      },
      body: JSON.stringify(body),
      redirect: "error",
    });
  } catch (err) {
    die(`Network error: ${(err as Error).message}`);
  }
  if (!isSameOrigin(url, response.url)) {
    die(`Error: refusing response redirected away from ${url}`);
  }
  if (response.status >= 300 && response.status < 400) {
    die(`Error: refusing redirect from ${url} (HTTP ${response.status})`);
  }
  const text = await response.text();
  if (response.status >= 400) {
    die(`HTTP ${response.status} from ${path}: ${text}`);
  }
  if (!text) return null;
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
}

async function cmdOrgHalt(args: string[]): Promise<void> {
  const [orgId] = positional(args);
  if (!orgId) die("Usage: asqav org halt <org_id> [--reason TEXT] [--yes]");
  if (!hasFlag(args, "yes") && !hasFlag(args, "y")) {
    die(
      "Refusing to halt without --yes. While halted, every new sign and countersign " +
        "fails closed with 403 until you run `asqav org resume`.",
    );
  }
  const reason = parseFlag(args, "reason");
  const body: Record<string, unknown> = {};
  if (reason) body.reason = reason;
  const out = (await sessionRequest(
    "POST",
    `/orgs/${pathSegment(orgId)}/emergency-halt`,
    body,
  )) as {
    emergency_halt_at?: string;
    emergency_halt_reason?: string;
  } | null;
  process.stdout.write(`Emergency halt RAISED for org ${orgId}.\n`);
  if (out?.emergency_halt_at) process.stdout.write(`halted_at: ${out.emergency_halt_at}\n`);
  if (out?.emergency_halt_reason) process.stdout.write(`reason:    ${out.emergency_halt_reason}\n`);
}

async function cmdOrgResume(args: string[]): Promise<void> {
  const [orgId] = positional(args);
  if (!orgId) die("Usage: asqav org resume <org_id>");
  const out = (await sessionRequest(
    "POST",
    `/orgs/${pathSegment(orgId)}/emergency-halt/deactivate`,
    {},
  )) as { emergency_halt?: boolean } | null;
  process.stdout.write(`Emergency halt LIFTED for org ${orgId}. Signing resumes.\n`);
  if (out && out.emergency_halt === false) {
    process.stdout.write("server confirms: emergency_halt=false\n");
  }
}

async function cmdKeysGenerate(args: string[]): Promise<void> {
  const algorithm = parseFlag(args, "algorithm") ?? "ed25519";
  const out = parseFlag(args, "out");
  if (algorithm === "ml-dsa-65") {
    die(
      "ml-dsa-65 keypair generation runs server-side; call `asqav agents create --algorithm ml-dsa-65`.",
    );
  }
  if (algorithm !== "ed25519" && algorithm !== "es256") {
    die(`unsupported_algorithm: ${algorithm}. Supported: ed25519, es256.`);
  }
  try {
    const kp = generateKeypair(algorithm as LocalSigningAlgorithm);
    if (out) {
      const fs = await import("node:fs/promises");
      // Write the PKCS#8 DER bytes (base64-decoded) so the file is the
      // raw key material the cloud signing path expects.
      const handle = await fs.open(out, "wx", 0o600);
      try {
        await handle.chmod(0o600);
        const mode = (await handle.stat()).mode & 0o777;
        if (mode !== 0o600) {
          throw new Error(`refusing ${out}: file mode is not 0600`);
        }
        await handle.writeFile(Buffer.from(kp.privateKeyPkcs8B64, "base64"));
      } finally {
        await handle.close();
      }
      process.stdout.write(`Private key (PKCS#8 DER) written to ${out} (mode 0600).\n`);
    }
    process.stdout.write(`--- public key (SPKI DER, base64) ---\n${kp.publicKeySpkiB64}\n`);
  } catch (err) {
    die(`Error generating keypair: ${(err as Error).message}`);
  }
}

async function cmdReplayVerify(args: string[]): Promise<void> {
  const [agentId, sessionId] = positional(args);
  if (!agentId || !sessionId) {
    die("Usage: asqav replay-verify <agent_id> <session_id> [--strict] [--output text|json]");
  }
  const strict = hasFlag(args, "strict");
  const output = parseFlag(args, "output") ?? "text";
  ensureApiKey();
  try {
    const data = await request<{
      steps?: Array<{
        signature_id?: string;
        signed_envelope?: Record<string, unknown>;
        previous_receipt_hash?: string;
        previousReceiptHash?: string;
      }>;
    }>("GET", `/agents/${pathSegment(agentId)}/sessions/${pathSegment(sessionId)}/replay`);
    const steps = Array.isArray(data.steps) ? data.steps : [];
    if (steps.length === 0) {
      die("Error: no replay steps returned by the cloud.");
    }
    const syntheticSteps = steps.filter((s) => !s.signed_envelope);
    const records = steps
      .filter((s) => !!s.signed_envelope)
      .map((s) => ({ signedEnvelope: s.signed_envelope as Record<string, unknown> }));
    const result = verifyChain(records);
    const chainValid = result.chainIntegrity && syntheticSteps.length === 0;
    const strictPass = strict ? chainValid : result.chainIntegrity;
    if (output === "json") {
      process.stdout.write(
        `${JSON.stringify(
          {
            compliance_chain_valid: chainValid,
            strict,
            strict_pass: strictPass,
            step_count: steps.length,
            synthetic_step_count: syntheticSteps.length,
            steps: result.steps,
          },
          null,
          2,
        )}\n`,
      );
    } else {
      process.stdout.write(`compliance_chain_valid: ${chainValid}\n`);
      process.stdout.write(`strict: ${strict}\n`);
      process.stdout.write(`steps: ${steps.length} (synthetic: ${syntheticSteps.length})\n`);
      for (const step of result.steps) {
        const ok = step.chainValid ? "ok  " : "FAIL";
        process.stdout.write(`  [${ok}] step ${step.index}\n`);
      }
      if (strict && syntheticSteps.length > 0) {
        process.stdout.write(
          `strict mode FAILED: ${syntheticSteps.length} step(s) lack signed_envelope.\n`,
        );
      }
    }
    if (!strictPass) process.exit(1);
  } catch (err) {
    die(`Error: ${(err as Error).message}`);
  }
}

const SUPPORTED_MIGRATIONS = new Set(["v3-20", "v3-21", "v3-22"]);

async function cmdMigrateRun(args: string[]): Promise<void> {
  const [migration] = positional(args);
  if (!migration) die("Usage: asqav migrate run v3-20|v3-21|v3-22");
  if (!SUPPORTED_MIGRATIONS.has(migration)) {
    die(`Error: unsupported migration ${migration}. Supported: ${[...SUPPORTED_MIGRATIONS].join(", ")}`);
  }
  const maintenanceKey = process.env.ASQAV_MAINTENANCE_KEY;
  if (!maintenanceKey) {
    die("Error: ASQAV_MAINTENANCE_KEY env var is required for migration commands.");
  }
  const apiKey = resolveApiKey();
  if (!apiKey) {
    die("Error: API key required. Run `asqav login` or set ASQAV_API_KEY.");
  }
  const baseUrl = resolveApiBase();
  if (!isAllowedServiceUrl(baseUrl)) {
    die(`Error: API base URL must use https (http allowed only for loopback): ${baseUrl}`);
  }
  const url = `${baseUrl.replace(/\/+$/, "")}/maintenance/run-migration-${migration}`;
  try {
    const response = await fetch(url, {
      method: "POST",
      headers: {
        "X-API-Key": apiKey,
        "X-Maintenance-Key": maintenanceKey,
        "Content-Type": "application/json",
        ...userAgentHeaders(),
      },
      body: "{}",
      redirect: "error",
    });
    if (!isSameOrigin(url, response.url)) {
      die(`Error: refusing response redirected away from ${url}`);
    }
    if (response.status >= 300 && response.status < 400) {
      die(`Error: refusing redirect from ${url} (HTTP ${response.status})`);
    }
    const text = await response.text();
    if (response.status >= 400) {
      die(`HTTP ${response.status} from /maintenance/run-migration-${migration}: ${text}`);
    }
    try {
      const parsed = JSON.parse(text);
      process.stdout.write(`${JSON.stringify(parsed, null, 2)}\n`);
    } catch {
      process.stdout.write(`${text}\n`);
    }
  } catch (err) {
    die(`Network error: ${(err as Error).message}`);
  }
}

// === onboarding commands (login / whoami / status / init) ===

function detectFramework(): string {
  let raw: string;
  try {
    raw = fs.readFileSync("package.json", "utf-8");
  } catch {
    return "typescript";
  }
  let names: string[] = [];
  try {
    const pkg = JSON.parse(raw) as {
      dependencies?: Record<string, string>;
      devDependencies?: Record<string, string>;
    };
    names = [
      ...Object.keys(pkg.dependencies ?? {}),
      ...Object.keys(pkg.devDependencies ?? {}),
    ];
  } catch {
    return "typescript";
  }
  const has = (needle: string) =>
    names.some((n) => n === needle || n.startsWith(`${needle}/`));
  if (has("langchain") || has("@langchain/core")) return "langchain";
  if (has("@openai/agents")) return "openai-agents";
  if (has("openai")) return "openai";
  if (has("@anthropic-ai/sdk") || has("anthropic")) return "anthropic";
  if (has("ai")) return "vercel-ai";
  if (has("@mastra/core") || has("mastra")) return "mastra";
  return "typescript";
}

function onboardingSnippet(framework: string): string {
  const action =
    {
      openai: "api:openai:chat",
      anthropic: "api:anthropic:messages",
      langchain: "api:langchain:invoke",
      "vercel-ai": "api:vercel-ai:generateText",
      mastra: "api:mastra:generate",
      "openai-agents": "api:openai-agents:run",
    }[framework] ?? "api:call";
  return (
    'import { govern } from "@asqav/sdk";\n' +
    "\n" +
    "// Key resolves from `asqav login` (or ASQAV_API_KEY)\n" +
    'const agent = await govern({ agentName: "my-agent" });\n' +
    "\n" +
    "const sig = await agent.sign({\n" +
    `  actionType: "${action}",\n` +
    '  context: { model: "gpt-4o" },\n' +
    "});\n" +
    "\n" +
    "console.log(sig.verificationUrl);\n"
  );
}

function resolveKeySource(explicit?: string): [string | null, string] {
  if (explicit) return [explicit, "arg"];
  const envKey = process.env.ASQAV_API_KEY;
  if (envKey) return [envKey, "env"];
  const fileKey = loadCredentials().api_key;
  if (typeof fileKey === "string" && fileKey) return [fileKey, "file"];
  return [null, "none"];
}

// Reads a line without echoing keystrokes. On a TTY, raw mode
// suppresses echo; on a pipe, readline is safe (nothing is echoed).
export function promptHidden(query: string): Promise<string> {
  process.stdout.write(query);

  if (!process.stdin.isTTY) {
    const rl = readline.createInterface({ input: process.stdin, terminal: false });
    return new Promise((resolve) => {
      rl.question("", (answer) => {
        rl.close();
        resolve(answer.trim());
      });
    });
  }

  return new Promise((resolve) => {
    const stdin = process.stdin;
    let buf = "";

    const cleanup = () => {
      stdin.removeListener("data", onData);
      stdin.setRawMode(false);
      stdin.pause();
    };

    const onData = (chunk: Buffer) => {
      for (const ch of chunk.toString("utf8")) {
        if (ch === "\u0003") {
          cleanup();
          process.stdout.write("\n");
          process.exit(130);
        } else if (ch === "\r" || ch === "\n") {
          cleanup();
          process.stdout.write("\n");
          resolve(buf);
          return;
        } else if (ch === "\x7f" || ch === "\b") {
          buf = buf.slice(0, -1);
        } else {
          buf += ch;
        }
      }
    };

    stdin.setRawMode(true);
    stdin.resume();
    stdin.on("data", onData);
  });
}

async function cmdLogin(args: string[]): Promise<void> {
  let apiKey = parseFlag(args, "api-key");
  const apiBase = parseFlag(args, "api-base");
  const force = hasFlag(args, "force");

  if (!apiKey) {
    apiKey = await promptHidden("Asqav API key: ");
  }
  if (!apiKey) {
    die("Error: an API key is required.");
  }

  const target = credentialsPath();
  if (fs.existsSync(target) && !force) {
    die(`Error: ${target} already exists. Re-run with --force to overwrite.`);
  }

  const base = apiBase || undefined;
  try {
    // Validate against the base being saved, not the file it replaces
    init({ apiKey, baseUrl: resolveApiBase(base, { useFile: false }) });
    await request<unknown>("GET", "/agents");
  } catch (err) {
    die(`Error: key validation failed: ${(err as Error).message}\nNothing was saved.`);
  }

  const written = saveCredentials(apiKey, base);
  process.stdout.write(`Saved API key to ${written}\n`);
  process.stdout.write(
    "The SDK and CLI now pick it up automatically (no ASQAV_API_KEY needed).\n",
  );
}

async function whoamiImpl(explicitKey?: string): Promise<void> {
  const [key, source] = resolveKeySource(explicitKey);
  if (key === null) {
    process.stdout.write(
      "No API key found (checked --api-key, ASQAV_API_KEY, ~/.asqav/credentials).\n",
    );
    process.stdout.write("Run `asqav login` to save one.\n");
    process.exit(1);
  }

  const base = resolveApiBase();
  process.stdout.write(`Key source: ${source}\n`);
  process.stdout.write(`API base:   ${base}\n`);

  let data: unknown;
  try {
    init({ apiKey: key, baseUrl: base });
    data = await request<unknown>("GET", "/agents");
  } catch (err) {
    die(`Key rejected by API: ${(err as Error).message}`);
  }

  const list = agentRows(data);
  process.stdout.write(`Key valid. ${list.length} agent(s) accessible.\n`);
}

async function cmdWhoami(args: string[]): Promise<void> {
  return whoamiImpl(parseFlag(args, "api-key"));
}

async function cmdStatus(args: string[]): Promise<void> {
  return whoamiImpl(parseFlag(args, "api-key"));
}

export interface OfflineInitDemoResult {
  receipt_id: string;
  action_type: string;
  algorithm: "ed25519";
  digest: string;
  signature: string;
  public_key_fingerprint: string;
  public_key_spki_b64: string;
  verified: boolean;
  verdict: "PASS" | "FAIL";
  receipt: Record<string, unknown>;
}

const ED25519_SPKI_PREFIX = Buffer.from("302a300506032b6570032100", "hex");

export function verifyOfflineInitDemo(
  receipt: Record<string, unknown>,
  signatureB64: string,
  publicKeySpkiB64: string,
): boolean {
  if (!signatureB64 || !publicKeySpkiB64) return false;
  const pubDer = Buffer.from(publicKeySpkiB64, "base64");
  const sigBuf = Buffer.from(signatureB64, "base64");
  if (
    pubDer.length !== 44 ||
    !pubDer.subarray(0, 12).equals(ED25519_SPKI_PREFIX) ||
    sigBuf.length !== 64
  ) {
    return false;
  }
  return verifyMessage("ed25519", publicKeySpkiB64, canonicalize(receipt), signatureB64);
}

export function runOfflineInitDemo(framework: string): OfflineInitDemoResult {
  const kp = generateKeypair("ed25519");
  const receipt: Record<string, unknown> = {
    receipt_id: `rcpt_demo_${randomUUID().replace(/-/g, "").slice(0, 12)}`,
    agent_name: "asqav-init-demo",
    action_type: "asqav:init-demo",
    context: {
      framework,
      demo: true,
      mode: "offline",
    },
    signed_at: new Date().toISOString(),
    algorithm: "ed25519",
  };
  const canonicalBytes = canonicalize(receipt);
  const digest = `sha256:${createHash("sha256").update(canonicalBytes).digest("hex")}`;
  const signature = signMessage("ed25519", kp.privateKeyPkcs8B64, canonicalBytes);
  const verified = verifyOfflineInitDemo(receipt, signature, kp.publicKeySpkiB64);
  const pubFingerprint = `sha256:${createHash("sha256")
    .update(Buffer.from(kp.publicKeySpkiB64, "base64"))
    .digest("hex")
    .slice(0, 16)}`;

  return {
    receipt_id: receipt.receipt_id as string,
    action_type: receipt.action_type as string,
    algorithm: "ed25519",
    digest,
    signature,
    public_key_fingerprint: pubFingerprint,
    public_key_spki_b64: kp.publicKeySpkiB64,
    verified,
    verdict: verified ? "PASS" : "FAIL",
    receipt,
  };
}

function writeInitSnippet(snippet: string): { writtenFile: string | null; writeStatus: string } {
  const target = "asqav_governance.ts";
  try {
    fs.writeFileSync(target, snippet, { encoding: "utf-8", flag: "wx" });
    return { writtenFile: target, writeStatus: `Wrote ${target}` };
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code !== "EEXIST") throw err;
    return { writtenFile: null, writeStatus: `${target} already exists; leaving it untouched.` };
  }
}

async function runCloudInitDemo(
  key: string,
  framework: string,
  writtenFile: string | null,
  jsonOut: boolean,
): Promise<void> {
  try {
    const agent = await govern({ apiKey: key, agentName: "asqav-init-demo" });
    const sig = await agent.sign({
      actionType: "asqav:init-demo",
      context: { label: "asqav init demo", demo: true },
    });
    if (jsonOut) {
      process.stdout.write(
        `${JSON.stringify(
          {
            mode: "cloud",
            framework,
            written_file: writtenFile,
            demo: { signature_id: sig.signatureId, action_type: "asqav:init-demo", verified: true },
            next_steps: [
              `asqav verify ${sig.signatureId}`,
              "asqav audit-pack export --help",
              "asqav audit-pack verify --help",
            ],
          },
          null,
          2,
        )}\n`,
      );
      return;
    }
    process.stdout.write(`\nDemo signature: ${sig.signatureId}\n`);
    process.stdout.write(`Verify it: asqav verify ${sig.signatureId}\n`);
  } catch (err) {
    die(`Demo sign failed: ${(err as Error).message}`);
  }
}

function emitOfflineInitDemo(
  framework: string,
  writtenFile: string | null,
  jsonOut: boolean,
): void {
  const offline = runOfflineInitDemo(framework);
  const nextSteps = [
    "asqav login",
    "asqav audit-pack export --help",
    "asqav audit-pack verify --help",
  ];
  if (jsonOut) {
    process.stdout.write(
      `${JSON.stringify(
        { mode: "offline", framework, written_file: writtenFile, demo: offline, next_steps: nextSteps },
        null,
        2,
      )}\n`,
    );
  } else {
    process.stdout.write("\nOffline cryptographic demo (no API key required):\n");
    process.stdout.write(
      `  Status:     ${offline.verdict} (ephemeral Ed25519 signature verified locally)\n`,
    );
    process.stdout.write(`  Receipt:    ${offline.receipt_id}\n`);
    process.stdout.write(`  Action:     ${offline.action_type}\n`);
    process.stdout.write(`  Algorithm:  ${offline.algorithm}\n`);
    process.stdout.write(`  Digest:     ${offline.digest}\n`);
    process.stdout.write(`  Signature:  ${offline.signature.slice(0, 32)}...\n`);
    process.stdout.write(`  Public key: ${offline.public_key_fingerprint}\n`);
    process.stdout.write("\nNext steps:\n");
    process.stdout.write("  asqav login                       # authenticate for cloud sync\n");
    process.stdout.write("  asqav audit-pack export --help    # export auditor compliance proof packs\n");
    process.stdout.write("  asqav audit-pack verify --help    # verify auditor compliance proof packs\n");
  }
  if (!offline.verified) {
    process.exit(1);
  }
}

async function cmdInit(args: string[]): Promise<void> {
  const write = hasFlag(args, "write");
  const demo = hasFlag(args, "demo");
  const local = hasFlag(args, "local");
  const jsonOut = hasFlag(args, "json");

  const framework = detectFramework();
  const snippet = onboardingSnippet(framework);
  const written = write ? writeInitSnippet(snippet) : { writtenFile: null, writeStatus: null };

  if (!jsonOut) {
    process.stdout.write(`Detected framework: ${framework}\n\n`);
    process.stdout.write(snippet);
    if (written.writeStatus) {
      process.stdout.write(`\n${written.writeStatus}\n`);
    }
  }

  if (!demo && !local) {
    if (jsonOut) {
      process.stdout.write(
        `${JSON.stringify(
          { mode: "snippet", framework, written_file: written.writtenFile, snippet },
          null,
          2,
        )}\n`,
      );
    }
    return;
  }

  const key = local ? null : resolveApiKey();
  if (key) {
    await runCloudInitDemo(key, framework, written.writtenFile, jsonOut);
    return;
  }
  emitOfflineInitDemo(framework, written.writtenFile, jsonOut);
}

// === Help / usage ===

function printHelp(): void {
  process.stdout.write(`asqav - AI agent governance CLI (TypeScript build)

Usage:
  asqav --version
  asqav login [--api-key KEY] [--api-base URL] [--force]    save key to ~/.asqav/credentials
  asqav whoami [--api-key KEY]                               show active key source + validate
  asqav status [--api-key KEY]                               alias for whoami
  asqav init [--write] [--demo] [--local] [--json]            print snippet or run demo
  asqav verify <signature_id> [--output text|json]
  asqav sign --agent-id ID --action-type T [--no-compliance-mode] [--action-json PATH|-]
             [--receipt-type protectmcp:decision|...] [--risk-class low|medium|high|unknown]
             [--sandbox-state enabled|disabled|unavailable] [--iteration-id ID]
             [--issuer-id LEGAL] [--policy-decision permit|deny|rate_limit]
             [--decision allow|deny|rate_limit] [--reason CODE]
             [--algorithm ml-dsa-65|ed25519|es256] [--policy-artefact PATH|-]
             [--session-id ID] [--valid-seconds N] [--output text|json]
  asqav agents list / create <name> / revoke <agent_id>
  asqav sessions list / end <session_id>
  asqav replay <agent_id> <session_id> [--json]
  asqav replay-verify <agent_id> <session_id> [--strict]          IETF chain
  asqav preflight <agent_id> <action_type> [--json]
  asqav budget check / record
  asqav approve <session_id> <entity_id>
  asqav compliance frameworks / export
  asqav audit-pack export --start ISO --end ISO --output-file PATH
                          [--organization-id ID] [--no-only-compliance]
  asqav audit-pack verify <bundle.json|-> [--output text|json]
  asqav audit-pack verify --offline <pack.json> [--jwks FILE] [--output text|json]
  asqav audit-pack policy <sha256:hex> [--output text|json]
  asqav payloads erase <signature_id> --yes                P4 right-to-erasure
  asqav org set-compliance-strict <org_id> --enable|--disable
  asqav org halt <org_id> [--reason TEXT] --yes            kill-switch (ASQAV_SESSION_TOKEN)
  asqav org resume <org_id>                                lift halt (ASQAV_SESSION_TOKEN)
  asqav keys generate --algorithm ed25519|es256 [--out priv.pem]
  asqav migrate run v3-20|v3-21|v3-22                      X-Maintenance-Key required

Run \`asqav login\` (or set ASQAV_API_KEY) to authenticate. Get a key at https://asqav.com.
Admin commands (org halt/resume) read a dashboard session token from ASQAV_SESSION_TOKEN.
`);
}

const SUBCOMMAND_HELP: Record<string, string> = {
  login: "Usage: asqav login [--api-key KEY] [--api-base URL] [--force]\nSave an API key to ~/.asqav/credentials.\n",
  whoami: "Usage: asqav whoami [--api-key KEY]\nShow active API key source and validate it.\n",
  status: "Usage: asqav status [--api-key KEY]\nAlias for `asqav whoami`.\n",
  init: "Usage: asqav init [--write] [--demo] [--local] [--json]\nPrint onboarding snippet or run an offline/cloud demo.\n",
  verify: "Usage: asqav verify <signature_id> [--output text|json]\n",
  sign: [
    "Usage: asqav sign --agent-id ID --action-type T [--no-compliance-mode] [--action-json PATH|-]",
    "                  [--receipt-type TYPE] [--risk-class low|medium|high|unknown]",
    "                  [--sandbox-state enabled|disabled|unavailable] [--iteration-id ID]",
    "                  [--issuer-id LEGAL] [--policy-decision permit|deny|rate_limit]",
    "                  [--decision allow|deny|rate_limit] [--reason CODE]",
    "                  [--algorithm ml-dsa-65|ed25519|es256] [--policy-artefact PATH|-]",
    "                  [--session-id ID] [--valid-seconds N] [--output text|json]",
    "",
  ].join("\n"),
  agents: "Usage: asqav agents (list | create <name> | revoke <agent_id> [--reason X])\n",
  "agents list": "Usage: asqav agents list\n",
  "agents create": "Usage: asqav agents create <name>\n",
  "agents revoke": "Usage: asqav agents revoke <agent_id> [--reason X]\n",
  sessions: "Usage: asqav sessions (list [--limit N] [--status S] [--agent ID] | end <session_id> [--status completed])\n",
  "sessions list": "Usage: asqav sessions list [--limit N] [--status S] [--agent ID]\n",
  "sessions end": "Usage: asqav sessions end <session_id> [--status completed]\n",
  replay: "Usage: asqav replay <agent_id> <session_id> [--json]\n",
  "replay-verify": "Usage: asqav replay-verify <agent_id> <session_id> [--strict] [--output text|json]\n",
  preflight: "Usage: asqav preflight <agent_id> <action_type> [--json]\n",
  budget: "Usage: asqav budget (check | record)\n",
  "budget check": "Usage: asqav budget check --agent-id <id> --limit N --estimated-cost N [--current-spend N] [--currency USD] [--json]\n",
  "budget record": "Usage: asqav budget record --agent-id <id> --action <type> --actual-cost N --limit N [--current-spend N] [--currency USD]\n",
  approve: "Usage: asqav approve <session_id> <entity_id> [--json]\n",
  compliance: "Usage: asqav compliance (frameworks | export --session <id> --output <path> [--framework eu_ai_act])\n",
  "compliance frameworks": "Usage: asqav compliance frameworks\n",
  "compliance export": "Usage: asqav compliance export --session <id> --output <path> [--framework eu_ai_act]\n",
  "audit-pack": [
    "Usage: asqav audit-pack (export | verify <bundle> | policy <digest>)",
    "",
    "Subcommands:",
    "  export --start ISO --end ISO --output-file PATH [--organization-id ID] [--no-only-compliance]",
    "  verify <bundle.json|-> [--output text|json]",
    "  verify --offline <pack.json> [--jwks FILE] [--output text|json]",
    "  policy <sha256:hex> [--output text|json]",
    "",
  ].join("\n"),
  "audit-pack export": "Usage: asqav audit-pack export --start ISO --end ISO --output-file PATH [--organization-id ID] [--no-only-compliance]\n",
  "audit-pack verify": "Usage: asqav audit-pack verify <bundle.json|-> [--output text|json]\n       asqav audit-pack verify --offline <pack.json> [--jwks FILE] [--output text|json]\n",
  "audit-pack policy": "Usage: asqav audit-pack policy <sha256:hex> [--output text|json]\n",
  payloads: "Usage: asqav payloads erase <signature_id> [--yes]\n",
  "payloads erase": "Usage: asqav payloads erase <signature_id> [--yes]\n",
  org: "Usage: asqav org (set-compliance-strict <org_id> --enable|--disable | halt <org_id> [--reason TEXT] [--yes] | resume <org_id>)\n",
  "org set-compliance-strict": "Usage: asqav org set-compliance-strict <org_id> --enable|--disable\n",
  "org halt": "Usage: asqav org halt <org_id> [--reason TEXT] [--yes]\n",
  "org resume": "Usage: asqav org resume <org_id>\n",
  keys: "Usage: asqav keys generate --algorithm ed25519|es256 [--out PATH]\n",
  "keys generate": "Usage: asqav keys generate --algorithm ed25519|es256 [--out PATH]\n",
  migrate: "Usage: asqav migrate run v3-20|v3-21|v3-22\n",
  "migrate run": "Usage: asqav migrate run v3-20|v3-21|v3-22\n",
};

function wantsHelp(args: string[]): boolean {
  return args.includes("--help") || args.includes("-h");
}

// === Dispatcher ===

type CliHandler = (args: string[]) => Promise<void> | void;

function subcommandRouter(usage: string, subs: Record<string, CliHandler>): CliHandler {
  return (args: string[]) => {
    const [sub, ...rest] = args;
    const handler = sub ? subs[sub] : undefined;
    if (!handler) die(usage);
    return handler(rest);
  };
}

const CLI_COMMANDS: Record<string, CliHandler> = {
  login: cmdLogin,
  whoami: cmdWhoami,
  status: cmdStatus,
  init: cmdInit,
  verify: cmdVerify,
  sign: cmdSign,
  agents: subcommandRouter("Usage: asqav agents (list | create <name> | revoke <agent_id>)", {
    list: () => cmdAgentsList(),
    create: cmdAgentsCreate,
    revoke: cmdAgentRevoke,
  }),
  sessions: subcommandRouter("Usage: asqav sessions (list | end <session_id>)", {
    list: cmdSessionsList,
    end: cmdSessionsEnd,
  }),
  replay: cmdReplay,
  "replay-verify": cmdReplayVerify,
  preflight: cmdPreflight,
  budget: subcommandRouter("Usage: asqav budget (check | record)", {
    check: cmdBudgetCheck,
    record: cmdBudgetRecord,
  }),
  approve: cmdApprove,
  compliance: subcommandRouter("Usage: asqav compliance (frameworks | export)", {
    frameworks: () => cmdComplianceFrameworks(),
    export: cmdComplianceExport,
  }),
  "audit-pack": subcommandRouter(
    "Usage: asqav audit-pack (export | verify <bundle> | policy <digest>)",
    { export: cmdAuditPackExport, verify: cmdAuditPackVerify, policy: cmdAuditPackPolicy },
  ),
  payloads: subcommandRouter("Usage: asqav payloads erase <signature_id> --yes", {
    erase: cmdPayloadsErase,
  }),
  org: subcommandRouter(
    "Usage: asqav org (set-compliance-strict <org_id> --enable|--disable | halt <org_id> | resume <org_id>)",
    { "set-compliance-strict": cmdOrgSetComplianceStrict, halt: cmdOrgHalt, resume: cmdOrgResume },
  ),
  keys: subcommandRouter("Usage: asqav keys generate --algorithm ed25519|es256 [--out PATH]", {
    generate: cmdKeysGenerate,
  }),
  migrate: subcommandRouter("Usage: asqav migrate run v3-20|v3-21|v3-22", {
    run: cmdMigrateRun,
  }),
};

function resolveSubcommandHelp(first: string, rest: string[]): string | undefined {
  const [sub] = rest;
  const subHelp = sub && !sub.startsWith("-") ? SUBCOMMAND_HELP[`${first} ${sub}`] : undefined;
  return subHelp ?? SUBCOMMAND_HELP[first];
}

export async function runCli(argv: string[]): Promise<void> {
  const [first, ...rest] = argv;
  if (!first || first === "-h" || first === "--help") {
    printHelp();
    return;
  }
  if (first === "-v" || first === "--version") {
    process.stdout.write(`asqav ${CLI_VERSION}\n`);
    return;
  }
  if (wantsHelp(rest)) {
    const helpText = resolveSubcommandHelp(first, rest);
    if (helpText) {
      process.stdout.write(helpText);
      return;
    }
  }
  const handler = CLI_COMMANDS[first];
  if (!handler) die(`Unknown command: ${first}\nRun 'asqav --help' for usage.`);
  return handler(rest);
}

// Entry point when invoked via the bin shim. The compiled bin file is
// `dist/cli.js`; re-export the runner so the bin script can call it.
if (process.argv[1]?.endsWith("/asqav") || process.argv[1]?.endsWith("/cli.js") || process.argv[1]?.endsWith("/cli.mjs")) {
  runCli(process.argv.slice(2)).catch((err) => die(`Error: ${(err as Error).message}`));
}
