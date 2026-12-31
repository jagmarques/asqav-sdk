#!/usr/bin/env python3
# Copyright 2026 Asqav
# SPDX-License-Identifier: Apache-2.0
"""Show which receipt kinds each offline verifier accepts, and try changes."""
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python" / "src"))
sys.path.insert(1, str(Path(__file__).resolve().parent.parent / "verifier" / "conformance-vectors"))

from asqav import strict_json
from asqav.verifier import verify_receipt as standalone
from asqav.verifier.oracle import runner
from asqav.verifier.oracle.adapters import aerf
from asqav.verifier.oracle.core import (
    VERDICT_UNVERIFIED,
    VERDICT_VERIFIED,
    VERDICT_VERIFIED_KEYED,
)

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "verifier" / "conformance-vectors"
REGISTRY = ROOT / "verifier" / "registry" / "type-namespaces.json"
FLAT_CONTRACT = ROOT / "contracts" / "flat-signed.json"
TS_SOURCE = ROOT / "typescript" / "src"
TS_DIST = ROOT / "typescript" / "dist" / "verifier" / "index.js"

SEED_PHRASE = b"asqav conformance corpus v1 run_all signing seed"
KID = "asqav-run-all-key"
HEX = "0123456789abcdef"
ALNUM = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz123456789"
CHUNK = 2000
#: Seconds one Node call may take for one chunk before the run is not measured
NODE_TIMEOUT = 600

#: What a verifier may say about a record it found nothing wrong with
ACCEPTED = frozenset({VERDICT_VERIFIED, VERDICT_VERIFIED_KEYED, "unanchored"})
LEGEND = (
    "unanchored = the signature and the other checks passed but no time anchor is proven; "
    "that verifier does not call the record verified",
    "unchecked = no check failed but one was skipped, so the record is neither accepted nor refused",
    "no-key = no usable key for the record, so its signature was not checked; a changed key name ends here",
    "A gap is a genuine record a verifier does not accept. Expiry never changes a verdict.",
)

SCOPE = (
    "Covers the three verifiers in this repository, not the cloud verifier and not the released "
    "binary. Needs no account and no network. Install dilithium-py and cryptography, and run "
    "npm ci && npm run build in typescript/."
)
EXIT_CODES = "Exit: 0 no gap and nothing accepted, 1 a gap or a finding, 2 not measured."

#: Corpus kinds: name -> (vector, format, signature path, unsigned members)
CORPUS_KINDS = {
    "asqav ML-DSA-65": ("asqav-06-mldsa65-payload-prod", "asqav-native", ("signature", "sig"), None),
    "asqav flat hash mode": ("asqav-10-hash-mode-multikey", "asqav-native", ("signature_b64",), None),
    "acta": ("acta-01-genesis", "acta", ("signature", "sig"), None),
    "aerf": ("aerf-01-genesis", "aerf", ("signature",), aerf._STRIP),
    "agentreceipts": ("agentreceipts-01-didkey-genesis", "agentreceipts", ("proof", "proofValue"), ("proof",)),
    "authproof": ("authproof-01-genesis-real-sdk", "authproof", ("signature",), ("signature",)),
    "pipelock-evidence-v2": ("pipelock-ev2-01-proxy-decision", "pipelock-evidence-v2",
                             ("signature", "signature"), ("signature",)),
    "w3c-vc": ("w3c-vc-01-didweb-happy-path", "w3c-vc", ("proof", "proofValue"), ("proof",)),
}
#: Kinds whose signature also covers the proof members beside proofValue
SIGNED_PROOF = ("w3c-vc",)


@dataclass
class Kind:
    """A genuine receipt of one kind, its keys and what its signature covers."""

    name: str
    receipt: dict
    keys: Any
    signature_path: tuple
    signed_paths: list
    verdicts: dict = field(default_factory=dict)
    checked: dict = field(default_factory=dict)
    accepted: dict = field(default_factory=dict)
    no_key: dict = field(default_factory=dict)


def registered_types() -> list[str]:
    """Every type name in the vendored registry, implemented or not."""
    return [n["namespace"] for n in json.loads(REGISTRY.read_text())["namespaces"]]


def mint(receipt_type: str) -> Kind:
    """Sign a minimal payload-mode receipt of one registered type."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    saved = sys.dont_write_bytecode
    try:
        # The corpus lock counts every file in that folder, bytecode too
        sys.dont_write_bytecode = True
        from gen_article_50_vectors import ISSUER
    finally:
        sys.dont_write_bytecode = saved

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
        "previousReceiptHash": standalone.FIRST_RECEIPT_SEED,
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
    """Load a verified corpus receipt and name its signed members."""
    vector, fmt, signature_path, unsigned = CORPUS_KINDS[name]
    receipt = strict_json.loads((CORPUS / vector / "receipt.json").read_text())
    if unsigned is not None:
        signed = [(k,) for k in receipt if k not in unsigned]
        if name in SIGNED_PROOF:
            signed += [("proof", k) for k in receipt["proof"] if k != "proofValue"]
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
        raise ValueError(f"unknown kind {unknown[0]!r}; known: {', '.join(names)}")
    if len(set(chosen)) != len(chosen):
        raise ValueError("duplicate kind in --kinds")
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
    # Skip a possible prefix and the trailing padding bits
    body = text.split(":")[-1]
    alphabet = HEX if set(body) <= set(HEX) else ALNUM
    return _other_char(rng, text, rng.randrange(10, len(text) - 3), alphabet)


def change(kind: Kind, rng: random.Random) -> dict:
    """Copy the genuine receipt with one signed member or signature changed."""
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
    """Yield chunks of distinct changed receipts as JSON, count in total."""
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


def _word(verdict: str, axes: list) -> str:
    """Keep "unverified" only when a check failed; a skip refuses nothing."""
    # Expiry never folds the verdict in any of the verifiers
    still_open = {(name, state) for name, state in axes if state != "PASS" and name != "expiry"}
    if verdict != VERDICT_UNVERIFIED or any(state == "FAIL" for _, state in still_open):
        return verdict
    if ("signature", "SKIPPED") in still_open:
        return "no-key"
    return "unanchored" if still_open == {("anchors", "SKIPPED")} else "unchecked"


def _standalone_verdict(receipt: dict, keys: Any) -> str:
    result = standalone.run_structured(receipt, keys or {"keys": []})
    return _word(result["verdict"], [(a["name"], a["result"]) for a in result["axes"]])


def _oracle_verdict(receipt: dict, keys: Any) -> str:
    result = runner.verify_inputs(receipt, None, None, keys)
    return _word(result.verdict, [(a.axis, a.result) for a in result.axes])


def python_standalone(texts: list[str], keys: Any) -> list[str]:
    """The single-file verifier, asqav/verifier/verify_receipt.py."""
    return _python_verdicts(lambda r: _standalone_verdict(r, keys), texts)


def python_oracle(texts: list[str], keys: Any) -> list[str]:
    """The multi-format Python verifier, asqav.verifier.oracle."""
    return _python_verdicts(lambda r: _oracle_verdict(r, keys), texts)


_TS_DRIVER = """
const v = require(process.argv[1]);
const job = JSON.parse(require('fs').readFileSync(0, 'utf8'));
const keys = job.keys === null ? null : v.parseJsonPreservingFloats(job.keys);
const context = Object.freeze({originatingEnvelope: null});
const out = job.texts.map((t) => {
  try {
    const r = v.verify(v.parseJsonPreservingFloats(t), v.ADAPTERS, keys, null, context);
    return [r.verdict, r.axes.map((a) => [a.axis, a.result])];
  } catch (e) { return ['crash:' + e.name, []]; }
});
process.stdout.write(JSON.stringify(out));
"""


def typescript(texts: list[str], keys: Any) -> list[str]:
    """The TypeScript verifier as built into typescript/dist."""
    job = json.dumps({"keys": None if keys is None else json.dumps(keys), "texts": texts})
    proc = subprocess.run(["node", "-e", _TS_DRIVER, str(TS_DIST)], input=job,
                          capture_output=True, text=True, encoding="utf-8", timeout=NODE_TIMEOUT)
    if proc.returncode != 0:
        raise RuntimeError(f"typescript verifier did not run: {proc.stderr.strip()[-300:]}")
    return [_word(verdict, axes) for verdict, axes in json.loads(proc.stdout)]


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
    elif any(p.stat().st_mtime > TS_DIST.stat().st_mtime for p in TS_SOURCE.rglob("*.ts")):
        missing.append("npm run build in typescript/, its sources are newer than dist")
    return missing


# === the run ===


def is_accepted(verdict: str) -> bool:
    """True when the verifier found nothing wrong with the record."""
    return verdict in ACCEPTED


def run(kinds: list[Kind], mutations: int, seed: int) -> list[dict]:
    """Fill each kind's cells; return each change not clearly refused."""
    findings = []
    share, extra = divmod(mutations, len(kinds))
    for i, kind in enumerate(kinds):
        genuine = [json.dumps(kind.receipt, ensure_ascii=False)]
        for name, verify in VERIFIERS.items():
            kind.verdicts[name] = verify(genuine, kind.keys)[0]
        # Refusing a changed record counts only after accepting the genuine one
        able = [n for n, v in kind.verdicts.items() if is_accepted(v)]
        kind.checked = dict.fromkeys(able, 0)
        kind.accepted = dict.fromkeys(able, 0)
        kind.no_key = dict.fromkeys(able, 0)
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
                    if verdict == "no-key":
                        kind.no_key[name] += 1
                    elif verdict != VERDICT_UNVERIFIED:
                        kind.accepted[name] += is_accepted(verdict)
                        findings.append({"kind": kind.name, "verifier": name,
                                         "verdict": verdict, "receipt": text})
    return findings


def summary(kinds: list[Kind], findings: list[dict]) -> dict:
    """The numbers of a run, ready for JSON."""
    gaps = [[k.name, n] for k in kinds for n, v in k.verdicts.items() if not is_accepted(v)]
    return {
        "kinds": len(kinds),
        "kinds_without_gap": sum(all(map(is_accepted, k.verdicts.values())) for k in kinds),
        "kinds_verified_everywhere": sum(set(k.verdicts.values()) == {VERDICT_VERIFIED} for k in kinds),
        "cells": len(kinds) * len(VERIFIERS),
        "gaps": gaps,
        "changed_records_per_kind": {k.name: max(k.checked.values(), default=0) for k in kinds},
        "changed_records_checked": sum(sum(k.checked.values()) for k in kinds),
        "changed_records_distinct": sum(max(k.checked.values(), default=0) for k in kinds),
        "changed_records_accepted": sum(sum(k.accepted.values()) for k in kinds),
        "changed_records_no_key": sum(sum(k.no_key.values()) for k in kinds),
        "changed_records_unchecked": sum(f["verdict"] == "unchecked" for f in findings),
        "crashes": sum(f["verdict"].startswith("crash:") for f in findings),
        "table": {k.name: k.verdicts for k in kinds},
        "findings": findings[:20],
    }


def report(result: dict, seconds: float) -> str:
    """The table, what its words mean, and the totals as text."""
    tried = result["changed_records_per_kind"]
    lines = ["| kind | " + " | ".join(VERIFIERS) + " | changed records |",
             "|---|" + "---|" * (len(VERIFIERS) + 1)]
    for name, verdicts in result["table"].items():
        lines.append(f"| {name} | " + " | ".join(verdicts[v] for v in VERIFIERS) + f" | {tried[name]} |")
    lines += [
        "",
        *LEGEND,
        "",
        f"kinds without a gap in any verifier: {result['kinds_without_gap']} of {result['kinds']}",
        f"kinds called verified by every verifier: {result['kinds_verified_everywhere']} of {result['kinds']}",
        f"gaps: {len(result['gaps'])} of {result['cells']} cells",
        f"changed records: {result['changed_records_distinct']} distinct of {result['mutations']} asked, "
        f"{result['changed_records_checked']} checks, "
        f"{result['changed_records_accepted']} accepted, {result['changed_records_unchecked']} unchecked, "
        f"{result['changed_records_no_key']} no-key, "
        f"{result['crashes']} crashes",
        f"seed: {result['seed']}, time: {seconds:.0f} s",
    ]
    untried = [name for name, count in tried.items() if not count]
    if untried:
        lines.append(f"no changed record tried, no verifier accepts the genuine one: {', '.join(untried)}")
    lines += [f"{f['verdict']} by {f['verifier']} ({f['kind']}): {f['receipt'][:400]}" for f in result["findings"]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0],
                                     epilog=" ".join((SCOPE, *LEGEND, EXIT_CODES)))
    parser.add_argument("--kinds", default="all", help="all, or names separated by commas")
    parser.add_argument("--mutations", type=int, default=1000, help="changed records over all kinds, at least one per kind")
    parser.add_argument("--seed", type=int, default=0, help="same seed, same changed records")
    parser.add_argument("--json", action="store_true", help="print the numbers as JSON")
    args = parser.parse_args(argv)
    try:
        missing = missing_tools()
        if missing:
            print("not measured, missing: " + "; ".join(missing), file=sys.stderr)
            return 2
        started = time.monotonic()
        kinds = load_kinds(args.kinds)
        if args.mutations < len(kinds):
            raise ValueError(f"--mutations {args.mutations} leaves some of {len(kinds)} kinds untried")
        findings = run(kinds, args.mutations, args.seed)
    except Exception as exc:  # exit 1 means a gap, so no error may end there
        print(f"not measured: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    result = {"seed": args.seed, "mutations": args.mutations, **summary(kinds, findings)}
    print(json.dumps(result, indent=2) if args.json else report(result, time.monotonic() - started))
    return 1 if result["gaps"] or findings else 0


if __name__ == "__main__":
    sys.exit(main())
