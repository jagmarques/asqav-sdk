# asqav

Python SDK for [asqav.com](https://asqav.com), the evidence layer for AI agents.

Every agent action gets a signed, hash-chained **compliance receipt**: ML-DSA-65 (FIPS 204,
post-quantum), timestamped against independent witnesses, and verifiable by anyone -
auditor, counterparty, regulator - **without an Asqav account and without trusting us**.

Zero native dependencies. Cryptography runs server-side.

## Install

```bash
pip install asqav
```

## Try locally (no API key)

Try offline Ed25519 signing or the local governance dashboard with no signup, no Docker, and no API key:

```bash
pip install "asqav[cli,verify]"
asqav init --local           # offline Ed25519 cryptographic demo
asqav demo                   # local dashboard at http://localhost:3030
```

## Quick start

```bash
pip install asqav
export ASQAV_API_KEY=<paste your key here>
```

```python
import asqav
asqav.init()
agent = asqav.Agent.create("my-first-agent")
receipt = agent.sign("test", {"hello": "world"})
print("Receipt:", receipt.verification_url)
```

The printed link is your signed receipt; anyone can open it. To keep the key out of your shell
profile, install the CLI with `pip install "asqav[cli]"` and run `asqav login` once; `asqav.init()`
then reads the saved key. `asqav quickstart` prints these steps again.

Check it from the shell with `asqav verify <signature_id>`, where the id is the last part of the
receipt URL. A fresh receipt reads `Signature: valid` with `Anchor: pending` until its timestamp
anchor confirms.

`asqav.govern(agent_name="my-agent")` folds `init()` and `Agent.create()` into one call.

## Verify it without an account

This is the point of the whole thing - the receipt stands on its own:

Run this right now, with no key and no signup:

```python
import asqav

# Live public receipt (valid ML-DSA-65 signature + confirmed witness anchor)
ok = asqav.verify("sig_V1mf-cgmdP1okMv8ib6qTA")
print(ok["verified"])         # True
print(ok["chain_hash"])       # recomputed on your machine from the canonical bytes

# Negative shape example (placeholder bytes, unknown kid -> fails closed)
bad = asqav.verify("sig_example_regulator_cold_verify_2026")
print(bad["verified"])        # False -- fails closed when evidence is absent
```

`sig_V1mf-cgmdP1okMv8ib6qTA` is a live public receipt that verifies end to end.
`sig_example_regulator_cold_verify_2026` is a deliberate **negative shape example**: its signature
bytes are placeholders and its `kid` resolves to no key, so the verifier returns `verified: false`
instead of waving it through. A verifier that says no when the evidence is absent is the only kind
worth having.

From the shell (the `cli` extra provides the `asqav` command):

```bash
pip install "asqav[cli]"
asqav verify <your_signature_id>
```

Offline or air-gapped, snapshot the keys once and verify with no network at all. This
re-derives the signature itself, so it needs the `verify` extra
(`dilithium-py` for ML-DSA-65, `cryptography` for the Ed25519 and ES256 axes - without it
those signatures report INCOMPLETE rather than verifying):

```bash
pip install "asqav[verify]"
```

```python
import asqav, json

jwks = asqav.fetch_jwks()                     # online, once
json.dump(jwks, open("jwks.json", "w"))

receipt = json.load(open("receipt.json"))     # offline from here
result  = asqav.verify_receipt_offline(receipt, json.load(open("jwks.json")))
assert result["verdict"] == "verified", result["axes"]
```

Pass `predecessor=prev_receipt` to check the hash-chain link too.
Guide: [offline and air-gapped verification](https://asqav.com/docs/offline-air-gapped-verification).

## No account? Sign locally and verify offline

Install `asqav[verify]` for local Ed25519 self-signed receipts that verify offline with zero
API key or network call. Consecutive local receipts for the same agent hash-chain across
pending items in the queue (`previousReceiptHash` resets to `0*64` once `sync()` drains the
queue). Without `cryptography`, `local_sign` queues unsigned (`signed=False`)
until you run `LocalQueue().sync()` with an API key.

```python
import asqav
from asqav.local import local_sign, LocalQueue

r = local_sign("my-agent", "api:openai:chat", {"model": "gpt-4o"})  # -> ~/.asqav/queue/
assert r.self_signed is True
res = asqav.verify_receipt_offline(r.receipt, r.jwks)
assert res["verdict"] == "verified"

# Later, optionally sync the queued actions to the cloud for ML-DSA-65 + witness anchors:
asqav.init(api_key="sk_...")
LocalQueue().sync()            # {"synced": N, "failed": M}
```

## Sign the MCP tool calls of one stdio server

`asqav wrap` goes before the server command in an MCP client's configuration. It needs
`asqav[cli,verify]`, no account and no network. A call that cannot be signed is not passed on.

```bash
asqav wrap --local --out calls.json -- python my_server.py
asqav verify calls.json --strict
```

What it does not do:

- It reads newline-delimited stdio only, not HTTP servers or an agent's built-in tools.
- A line that cannot be read safely is passed on, signed as unread, and makes
  `verify --strict` fail. A server that prints logs with a brace to stdout causes that too.
- A receipt holds the tool name and request id in clear and a SHA-256 of the line, not the
  arguments. Its decision `allow` means no policy was checked.
- A receipt proves that the call was seen and signed, not that it ran. If signing fails partway
  through a batch, the whole batch is refused. Receipts for calls signed before the failure remain.
- `--strict` refuses a run without an end receipt, also when later runs followed. After a
  killed run, start a new file. No check finds a chain that was deleted, cut back to an
  earlier end receipt, or rewritten by whoever holds the key.
- Give each server its own file: a file in use is refused, so two sessions with the same
  configuration do not run side by side. A new file is private to you, an existing file
  keeps its mode.
- The server runs as the same user and can read the key.

## Data handling modes

The SDK picks the safer default for where you point it:

- **Cloud (`*.asqav.com`)**: hash-only. A SHA-256 fingerprint is computed locally and only
  the hash plus `action_type`, `agent_id`, `session_id`, `model_name`, `tool_name` is sent.
  Prompts and tool arguments never leave your side.
- **Self-hosted**: full payload, so the server can run policy checks and richer audit.

```python
asqav.init(api_key="...", base_url="https://api.asqav.com", mode="hash-only")
```

## High-value actions

For regulated or high-risk actions, pass envelope fields that an auditor will look for:

```python
sig = agent.sign(
    "payment.wire_transfer",
    {"amount_eur": 850000, "beneficiary_iban": "DE89370400440532013000"},
    receipt_type="protectmcp:decision",
    risk_class="high",                 # low | medium | high | unknown
    issuer_id="legal:Acme GmbH",       # LEI, EIN, CIK or W3C DID
    iteration_id="task-2026-Q2-4821",  # logical task, distinct from session
    invocation_ref="toolu_abc123",  # one tool invocation; no uniqueness, de-dup, or exactly-once
)
```

`nonce` is an opaque per-call token (12 random bytes when omitted). The cloud refuses a
value a live signature for the same agent in the same organisation already holds, answering
HTTP 409, so the field bounds replay while that earlier receipt is inside its validity
window. A receipt whose `valid_until` has passed frees the token; one signed with no expiry
keeps it.

## CLI

```bash
asqav whoami                       # active key source, validated
asqav init                         # print a ready-to-paste snippet
asqav verify <signature_id>        # verify a receipt (no key needed)
asqav sign --agent-id ID --action-type T --action-json action.json
asqav agents list | create | revoke
asqav replay-verify <agent_id> <session_id> [--strict]
asqav audit-pack export --start ISO --end ISO --output-file bundle.json
asqav payloads erase <signature_id>          # right-to-erasure
asqav wrap --local --out calls.json -- COMMAND   # sign MCP tool calls
```

Full command reference: [asqav.com/docs/cli](https://asqav.com/docs/cli).

## Framework integrations

Native callbacks under `asqav.extras.*` for **LangChain**, **CrewAI**, **LiteLLM**,
**OpenAI Agents** and others, plus a pytest plugin. Adapters install behind documented
extras (`asqav[langchain]`, `asqav[litellm]`, `asqav[openai-agents]`).
See [integrations](https://asqav.com/docs/integrations) and
[pytest plugin](https://asqav.com/docs/pytest-plugin).

## What a receipt does not prove

Stated plainly, because an auditor will ask:

- **Not that the action ran, or ran once.** A receipt records a decision and the bytes that
  passed through, never the effect. A retry produces a second receipt.
- **Not that the policy was correct.** `policy_digest` proves which policy artefact existed,
  not that it was the right one.
- **Not that the environment was intact.** No field here carries a remote attestation result.
- **Not which agent signed an attestation document.** `verify_attestation` reports `valid` when
  the signature covers the document and the API names no other agent as signer. Rely on
  `agent_confirmed` for the agent's identity, it stays False while the API hides the signer.
- **Tamper-evident, not tamper-proof.** Modification is detectable, not prevented.

The full list is in the IETF profile under "What a Compliance Receipt Does Not Prove".

## Reference

| Topic | Docs |
|---|---|
| Threat-framework mappings (MITRE, OWASP, NIST AI RMF, ISO 42001, EU AI Act) | [threat-framework-mapping](https://asqav.com/docs/threat-framework-mapping) |
| NSA CSI U/OO/6030316-26 receipt fields | [nsa-mcp-csi-alignment](https://asqav.com/docs/nsa-mcp-csi-alignment) |
| Build provenance (`executable_hash`, `sbom_digest`, SLSA) | [executable-hash-and-sbom-provenance](https://asqav.com/docs/executable-hash-and-sbom-provenance) |
| Witness policy and multi-witness anchoring | [multi-witness-anchoring](https://asqav.com/docs/multi-witness-anchoring) |
| Binding tool output (`result_digest`) | [result-digest](https://asqav.com/docs/result-digest) |
| Configuration-change receipts | [configuration-change-receipts](https://asqav.com/docs/configuration-change-receipts) |
| Code-authorship receipts | [code-authorship-receipts](https://asqav.com/docs/code-authorship-receipts) |
| Structured receipts (optional schema) | [structured-receipts](https://asqav.com/docs/structured-receipts) |
| Bring-your-own DLP / policy detectors | [scanning](https://asqav.com/docs/scanning) |
| Audit Pack export | [compliance](https://asqav.com/docs/compliance) |
| Independent verification protocol | [independent-verification](https://asqav.com/docs/independent-verification) |

## Requirements

Python 3.11+. Uses `httpx`. Zero native dependencies.

## Standards

Profiled in the IETF Internet-Draft
[`draft-marques-asqav-compliance-receipts`](https://datatracker.ietf.org/doc/draft-marques-asqav-compliance-receipts/),
an Independent Submission profiling
[`draft-farley-acta-signed-receipts`](https://datatracker.ietf.org/doc/draft-farley-acta-signed-receipts/).
Aligns with NIST FIPS 204 (ML-DSA), RFC 8785 (JCS) and NSA CSI U/OO/6030316-26.

## Links

[Docs](https://asqav.com/docs) · [SDK guide](https://asqav.com/docs/sdk) ·
[Repository](https://github.com/jagmarques/asqav-sdk) ·
[Discovery descriptor](https://asqav.com/.well-known/governance.json)

## License

The SDK uses [Elastic License 2.0](LICENSE). The standalone
`asqav/verifier/verify_receipt.py` file has an Apache-2.0 header;
its terms are included in [licenses/Apache-2.0.txt](licenses/Apache-2.0.txt).
The broader verifier package and oracle remain under Elastic terms.

Wheels and source distributions include these terms and the file-scope
[NOTICE](NOTICE). Their combined license expression describes the separate
file scopes; it does not offer a choice of licenses for the SDK.
