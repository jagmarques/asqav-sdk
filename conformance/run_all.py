#!/usr/bin/env python3
# Copyright 2026 Asqav
# SPDX-License-Identifier: Apache-2.0
"""Show which receipt kinds each offline verifier accepts, and try changed records.

Every registered type is minted as a small Ed25519 receipt from a published seed;
the other kinds come from verifier/conformance-vectors. No network, no account.
A changed record differs from a verified one in one signed member or in one
signature character, so every verifier must refuse it.

Usage: python conformance/run_all.py --kinds all --mutations 10000
Needs: pip install dilithium-py cryptography; npm ci && npm run build in typescript/
"unanchored" means every check passed but the receipt carries no time anchor this
verifier can prove; the single-file verifier then withholds the word verified.
Exit: 0 no gap and nothing accepted, 1 a gap or an accepted change, 2 not measured.
"""
from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import json
import random
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python" / "src"))

from asqav import strict_json  # noqa: E402
from asqav.verifier import verify_receipt as standalone  # noqa: E402
from asqav.verifier.oracle import runner  # noqa: E402

CORPUS = ROOT / "verifier" / "conformance-vectors"
REGISTRY = ROOT / "verifier" / "registry" / "type-namespaces.json"
FLAT_CONTRACT = ROOT / "contracts" / "flat-signed.json"
TS_DIST = ROOT / "typescript" / "dist" / "verifier" / "index.js"

SEED_PHRASE = b"asqav conformance corpus v1 run_all signing seed"
KID = "asqav-run-all-key"
ISSUER = "Asqav Ltd"
HEX = "0123456789abcdef"
ALNUM = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz123456789"
CHUNK = 2000

#: Kinds taken from the corpus: name -> (vector, format, signature path, unsigned members).
CORPUS_KINDS = {
    "asqav ML-DSA-65": ("asqav-06-mldsa65-payload-prod", "asqav-native", ("signature", "sig"), None),
    "asqav flat hash mode": ("asqav-10-hash-mode-multikey", "asqav-native", ("signature_b64",), None),
    "acta": ("acta-01-genesis", "acta", ("signature", "sig"), None),
    "aerf": ("aerf-01-genesis", "aerf", ("signature",),
             ("signature", "timestamp", "parent_signature", "parent_key_id", "log_inclusion_proof")),
    "agentreceipts": ("agentreceipts-01-didkey-genesis", "agentreceipts", ("proof", "proofValue"), ("proof",)),
    "authproof": ("authproof-01-genesis-real-sdk", "authproof", ("signature",), ("signature",)),
    "pipelock-evidence-v2": ("pipelock-ev2-01-proxy-decision", "pipelock-evidence-v2",
                             ("signature", "signature"), ("signature",)),
    "w3c-vc": ("w3c-vc-01-didweb-happy-path", "w3c-vc", ("proof", "proofValue"), ("proof",)),
}


@dataclass
class Kind:
    """One receipt kind: a genuine receipt, its keys and what its signature covers."""

    name: str
    receipt: dict
    keys: Any
    signature_path: tuple
    signed_paths: list
    verdicts: dict = field(default_factory=dict)
    checked: dict = field(default_factory=dict)
    accepted: dict = field(default_factory=dict)


def registered_types() -> list[str]:
    """Every type name in the vendored registry, implemented or not."""
    return [n["namespace"] for n in json.loads(REGISTRY.read_text())["namespaces"]]


def mint(receipt_type: str) -> Kind:
    """Sign a minimal payload-mode receipt of one registered type."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    key = Ed25519PrivateKey.from_private_bytes(hashlib.sha256(SEED_PHRASE).digest())
    digest = hashlib.sha256(receipt_type.encode()).hexdigest()
    payload = {
        "v": 1,
        "action_id": "act_run_all",
        "agent_id": "agt_run_all",
        "org_id": "org_run_all",
        "policy_digest": "sha256:" + hashlib.sha256(b"policy").hexdigest(),
        "type": receipt_type,
        "issued_at": "2026-10-18T00:00:00+00:00",
        "issuer_id": ISSUER,
        "action_ref": "sha256:" + digest,
        "payload_digest": {"hash": digest, "size": len(receipt_type)},
        "previousReceiptHash": "0" * 64,
        "decision": "allow" if receipt_type == "protectmcp:decision" else "observation",
        "mode": "payload",
        "action_type": "conformance:run-all",
    }
    signed = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    receipt = {
        "payload": payload,
        "signature": {
            "alg": "Ed25519",
            "kid": KID,
            "sig": base64.b64encode(key.sign(signed.encode("utf-8"))).decode(),
        },
        "anchors": [],
    }
    public = key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    jwks = {"keys": [{"kid": KID, "issuer_id": ISSUER, "alg": "Ed25519", "status": "active",
                      "public_key": base64.b64encode(public).decode()}]}
    return Kind(receipt_type, receipt, jwks, ("signature", "sig"), [("payload",)])


def from_corpus(name: str) -> Kind:
    """Load a verified corpus receipt and name the members its signature covers."""
    vector, fmt, signature_path, unsigned = CORPUS_KINDS[name]
    receipt = strict_json.loads((CORPUS / vector / "receipt.json").read_text())
    if unsigned is not None:
        signed = [(k,) for k in receipt if k not in unsigned]
    elif isinstance(receipt.get("payload"), dict):
        signed = [("payload",)]
    else:
        contract = json.loads(FLAT_CONTRACT.read_text())
        signed = [(k,) for k in contract["required"] + contract["optional"] if k in receipt]
    return Kind(name, receipt, runner._key_provider(CORPUS / vector, fmt), signature_path, signed)


def load_kinds(wanted: str) -> list[Kind]:
    """All kinds, or the comma-separated names; an unknown name is an error."""
    names = registered_types() + list(CORPUS_KINDS)
    chosen = names if wanted == "all" else [n.strip() for n in wanted.split(",")]
    unknown = [n for n in chosen if n not in names]
    if unknown:
        raise SystemExit(f"unknown kind {unknown[0]!r}; known: {', '.join(names)}")
    return [from_corpus(n) if n in CORPUS_KINDS else mint(n) for n in chosen]


# === changed records ===


def _nodes(value: Any, path: tuple):
    yield path
    if isinstance(value, dict):
        for key in value:
            yield from _nodes(value[key], path + (key,))
    elif isinstance(value, list):
        for i, item in enumerate(value):
            yield from _nodes(item, path + (i,))


def _get(doc: Any, path: tuple) -> Any:
    for part in path:
        doc = doc[part]
    return doc


def _other_char(rng: random.Random, text: str, at: int, alphabet: str) -> str:
    return text[:at] + rng.choice([c for c in alphabet if c != text[at]]) + text[at + 1:]


def _changed_leaf(rng: random.Random, value: Any) -> Any:
    if isinstance(value, bool):
        return not value
    if isinstance(value, (int, float)):
        return value + rng.randint(1, 1_000_000)
    if isinstance(value, str) and value:
        return _other_char(rng, value, rng.randrange(len(value)), ALNUM)
    return "x" + format(rng.getrandbits(40), "x")


def _changed_signature(rng: random.Random, text: str) -> str:
    # Skip a possible prefix and the trailing padding bits.
    body = text.split(":")[-1]
    alphabet = HEX if set(body) <= set(HEX) else ALNUM
    return _other_char(rng, text, rng.randrange(10, len(text) - 3), alphabet)


def change(kind: Kind, rng: random.Random) -> dict:
    """A copy of the genuine receipt with one signed member or the signature changed."""
    doc = copy.deepcopy(kind.receipt)
    if rng.random() < 0.1:
        path = kind.signature_path
        _get(doc, path[:-1])[path[-1]] = _changed_signature(rng, _get(doc, path))
        return doc
    root = rng.choice(kind.signed_paths)
    path = rng.choice(list(_nodes(_get(doc, root), root)))
    value, parent = _get(doc, path), _get(doc, path[:-1])
    if len(path) > 1 and rng.random() < 0.1:
        del parent[path[-1]]
    elif isinstance(value, dict):
        value["x_" + format(rng.getrandbits(40), "x")] = rng.randint(0, 9)
    elif isinstance(value, list):
        value.append(rng.randint(0, 1_000_000))
    else:
        parent[path[-1]] = _changed_leaf(rng, value)
    return doc


def changed_records(kind: Kind, count: int, rng: random.Random):
    """Yield chunks of distinct changed receipts as JSON text, count in total."""
    seen = {hashlib.sha256(json.dumps(kind.receipt).encode()).digest()}
    chunk: list[str] = []
    made = 0
    while made < count:
        text = json.dumps(change(kind, rng), ensure_ascii=False)
        mark = hashlib.sha256(text.encode()).digest()
        if mark in seen:
            continue
        seen.add(mark)
        chunk.append(text)
        made += 1
        if len(chunk) == CHUNK or made == count:
            yield chunk
            chunk = []


# === verifiers: receipts as JSON text in, one verdict per receipt out ===


def _python_verdicts(verify: Callable[[dict], str], texts: list[str]) -> list[str]:
    out = []
    for text in texts:
        try:
            out.append(verify(strict_json.loads(text)))
        except Exception as exc:  # a crash is reported, never read as a refusal
            out.append(f"crash:{type(exc).__name__}")
    return out


def _standalone_verdict(receipt: dict, keys: Any) -> str:
    result = standalone.run_structured(receipt, keys or {"keys": []})
    # Expiry never folds the verdict in any of the verifiers.
    open_axes = {(a["name"], a["result"]) for a in result["axes"] if a["result"] != "PASS" and a["name"] != "expiry"}
    return "unanchored" if open_axes == {("anchors", "SKIPPED")} else result["verdict"]


def python_standalone(texts: list[str], keys: Any) -> list[str]:
    """The single-file verifier, asqav/verifier/verify_receipt.py."""
    return _python_verdicts(lambda r: _standalone_verdict(r, keys), texts)


def python_oracle(texts: list[str], keys: Any) -> list[str]:
    """The multi-format Python verifier, asqav.verifier.oracle."""
    return _python_verdicts(lambda r: runner.verify_inputs(r, None, None, keys).verdict, texts)


_TS_DRIVER = """
const v = require(process.argv[1]);
const job = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const keys = job.keys === null ? null : v.parseJsonPreservingFloats(job.keys);
const context = Object.freeze({originatingEnvelope: null});
const out = job.texts.map((t) => {
  try { return v.verify(v.parseJsonPreservingFloats(t), v.ADAPTERS, keys, null, context).verdict; }
  catch (e) { return 'crash:' + e.name; }
});
process.stdout.write(JSON.stringify(out));
"""


def typescript(texts: list[str], keys: Any) -> list[str]:
    """The TypeScript verifier as built into typescript/dist."""
    job = json.dumps({"keys": None if keys is None else json.dumps(keys), "texts": texts})
    proc = subprocess.run(["node", "-e", _TS_DRIVER, str(TS_DIST)], input=job,
                          capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        raise RuntimeError(f"typescript verifier did not run: {proc.stderr.strip()[-300:]}")
    return json.loads(proc.stdout)


VERIFIERS: dict[str, Callable[[list[str], Any], list[str]]] = {
    "python-standalone": python_standalone,
    "python-oracle": python_oracle,
    "typescript": typescript,
}


def missing_tools() -> list[str]:
    """What this machine lacks to measure every cell."""
    missing = []
    for module, package in (("cryptography", "cryptography"), ("dilithium_py", "dilithium-py")):
        try:
            __import__(module)
        except ImportError:
            missing.append(f"pip install {package}")
    if shutil.which("node") is None:
        missing.append("node 22")
    if not TS_DIST.exists():
        missing.append("npm ci && npm run build in typescript/")
    return missing


# === the run ===


def is_accepted(verdict: str) -> bool:
    """True when the verifier found nothing wrong with the record."""
    return verdict.startswith("verified") or verdict == "unanchored"


def run(kinds: list[Kind], mutations: int, seed: int) -> list[dict]:
    """Fill each kind's cells; return the accepted changes, with their receipts."""
    findings = []
    share, extra = divmod(mutations, len(kinds))
    for i, kind in enumerate(kinds):
        genuine = [json.dumps(kind.receipt, ensure_ascii=False)]
        for name, verify in VERIFIERS.items():
            kind.verdicts[name] = verify(genuine, kind.keys)[0]
        # Refusing a changed record counts only after accepting the genuine one.
        able = [n for n, v in kind.verdicts.items() if is_accepted(v)]
        kind.checked = dict.fromkeys(able, 0)
        kind.accepted = dict.fromkeys(able, 0)
        if not able:
            continue
        rng = random.Random(f"{seed}:{kind.name}")
        for texts in changed_records(kind, share + (i < extra), rng):
            for name in able:
                verdicts = VERIFIERS[name](texts, kind.keys)
                if len(verdicts) != len(texts):
                    raise RuntimeError(f"{name} answered {len(verdicts)} of {len(texts)} records")
                kind.checked[name] += len(verdicts)
                for text, verdict in zip(texts, verdicts):
                    if verdict != "unverified":
                        kind.accepted[name] += is_accepted(verdict)
                        findings.append({"kind": kind.name, "verifier": name,
                                         "verdict": verdict, "receipt": text})
    return findings


def summary(kinds: list[Kind], findings: list[dict]) -> dict:
    """The numbers of a run, ready for JSON."""
    gaps = [[k.name, n] for k in kinds for n, v in k.verdicts.items() if not is_accepted(v)]
    return {
        "kinds": len(kinds),
        "kinds_proven_everywhere": sum(all(map(is_accepted, k.verdicts.values())) for k in kinds),
        "kinds_verified_everywhere": sum(set(k.verdicts.values()) == {"verified"} for k in kinds),
        "cells": len(kinds) * len(VERIFIERS),
        "gaps": gaps,
        "changed_records_checked": sum(sum(k.checked.values()) for k in kinds),
        "changed_records_distinct": sum(max(k.checked.values(), default=0) for k in kinds),
        "changed_records_accepted": sum(sum(k.accepted.values()) for k in kinds),
        "crashes": sum(f["verdict"].startswith("crash:") for f in findings),
        "table": {k.name: k.verdicts for k in kinds},
        "findings": findings[:20],
    }


def report(result: dict, seconds: float) -> str:
    """The table and totals as text."""
    lines = ["| kind | " + " | ".join(VERIFIERS) + " |", "|---|" + "---|" * len(VERIFIERS)]
    for name, verdicts in result["table"].items():
        lines.append(f"| {name} | " + " | ".join(verdicts[v] for v in VERIFIERS) + " |")
    lines += [
        "",
        f"kinds proven by every verifier: {result['kinds_proven_everywhere']} of {result['kinds']}",
        f"kinds called verified by every verifier: {result['kinds_verified_everywhere']} of {result['kinds']}",
        f"gaps: {len(result['gaps'])} of {result['cells']} cells",
        f"changed records: {result['changed_records_distinct']} distinct, "
        f"{result['changed_records_checked']} checks, "
        f"{result['changed_records_accepted']} accepted, {result['crashes']} crashes",
        f"time: {seconds:.0f} s",
    ]
    lines += [f"{f['verdict']} by {f['verifier']} ({f['kind']}): {f['receipt'][:400]}" for f in result["findings"]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--kinds", default="all", help="all, or names separated by commas")
    parser.add_argument("--mutations", type=int, default=1000, help="changed records over all kinds")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--json", action="store_true", help="print the numbers as JSON")
    args = parser.parse_args(argv)
    if args.mutations < 0:
        parser.error("--mutations must be 0 or more")
    missing = missing_tools()
    if missing:
        print("not measured, missing: " + "; ".join(missing), file=sys.stderr)
        return 2
    started = time.monotonic()
    kinds = load_kinds(args.kinds)
    try:
        findings = run(kinds, args.mutations, args.seed)
    except RuntimeError as exc:
        print(f"not measured: {exc}", file=sys.stderr)
        return 2
    result = summary(kinds, findings)
    print(json.dumps(result, indent=2) if args.json else report(result, time.monotonic() - started))
    return 1 if result["gaps"] or findings else 0


if __name__ == "__main__":
    sys.exit(main())
