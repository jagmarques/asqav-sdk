# Copyright 2026 Asqav
# SPDX-License-Identifier: Apache-2.0
"""A short seeded fuzz run of the server answers."""

from __future__ import annotations

import ast
import copy
import hashlib
import itertools
import json
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests import fuzz_targets
from tests.tsa_testkit import mint_ml_dsa_anchor

SEED = 1224
GENESIS = "asqav-01-genesis-permit"
DID_GENESIS = "agentreceipts-01-didkey-genesis"


def test_short_run_has_no_findings():
    result = fuzz_targets.fuzz("server-answers", SEED, runs=4000)
    assert result["runs"] == 4000
    assert list(result["findings"]) == []


@pytest.mark.parametrize("lookup", [False, True])
def test_negctl_pre_request_failure_is_recorded(monkeypatch, lookup):
    # NEGCTL: the public health check tries DNS before sending its request
    target = fuzz_targets.ServerAnswers()
    case = {"call": "health_check", "status": 200, "body": b'{"ok":true}'}
    monkeypatch.setattr(target, "make", lambda _rng: case)
    monkeypatch.setitem(fuzz_targets.TARGETS, "server-answers", lambda: target)
    if lookup:
        monkeypatch.setattr(
            fuzz_targets._transport, "_get", lambda _: socket.getaddrinfo("localhost", 80)
        )
    result = fuzz_targets.fuzz("server-answers", SEED, runs=1)
    if lookup:
        assert [key for key in result["findings"] if key.startswith("AssertionError ")]
    else:
        assert result["outcomes"] == {"answered": 1}
        assert not result["findings"]


@pytest.mark.parametrize(
    "vector, member, signed",
    [
        ("aerf-01-genesis", "action", True),
        ("aerf-01-genesis", "signature", False),
        ("acta-01-genesis", "payload", True),
        ("pipelock-ev2-01-proxy-decision", "payload", True),
        ("authproof-01-genesis-real-sdk", "signature", False),
    ],
)
def test_negctl_signed_only(monkeypatch, vector, member, signed):
    # NEGCTL: a planted verifier answers verified to a changed receipt.
    # Only a changed signed part is a finding; the push gate needs a short name
    target = fuzz_targets.Receipts()
    source = next(i for n, _f, i in target.rows if n == vector)
    receipt = {**source[0], member: {"changed": 1}}
    case = {
        "vector": vector,
        "slot": 0,
        "inputs": [receipt, *source[1:]],
        "engine": "oracle",
    }
    monkeypatch.setattr(
        fuzz_targets.runner, "verify_inputs", lambda *_a: SimpleNamespace(verdict="verified")
    )
    try:
        seen = target.run(case)
    except fuzz_targets.Finding as found:
        seen = f"finding: {found}"
    finding = f"finding: changed receipt answered verified: {vector}"
    assert seen == (finding if signed else "oracle verified")


def test_negctl_a_verifier_that_passes_everything_is_found(monkeypatch):
    # NEGCTL: the clean run again, with both verifiers answering verified
    monkeypatch.setattr(
        fuzz_targets.runner, "verify_inputs", lambda *_a: SimpleNamespace(verdict="verified")
    )
    monkeypatch.setattr(
        fuzz_targets.verify_receipt, "run_structured", lambda *_a, **_k: {"verdict": "verified"}
    )
    result = fuzz_targets.fuzz("receipts", SEED, runs=200)
    assert [key for key in result["findings"] if "changed receipt answered verified" in key]


def _outcome(target, case) -> str:
    try:
        return target.run(case)
    except Exception as found:
        return f"{type(found).__name__}: {found}"


@pytest.mark.parametrize("vector", ["asqav-05-hash-mode-prod", GENESIS])
def test_negctl_signed_json_type_change(monkeypatch, vector):
    # NEGCTL: preserve everything except one signed JSON value's type
    target = fuzz_targets.Receipts()
    source = next(i for n, _f, i in target.rows if n == vector)
    receipt = dict(source[0])
    case = {"vector": vector, "slot": 0, "inputs": [receipt, *source[1:]], "engine": "oracle"}
    monkeypatch.setattr(
        fuzz_targets.runner, "verify_inputs", lambda *_a: SimpleNamespace(verdict="verified")
    )
    assert target.run(case) == "oracle verified"
    if vector == GENESIS:
        assert type(receipt["payload"]["v"]) is int and receipt["payload"]["v"] == 1
        receipt["payload"] = {**receipt["payload"], "v": True}
    else:
        assert receipt["metadata"] == {}
        receipt["metadata"] = None
    assert _outcome(target, case) == f"Finding: changed receipt answered verified: {vector}"


@pytest.mark.parametrize("change", [None, {"changed": 1}, {"v": True}])
def test_negctl_a_receipt_file_passed_with_exit_zero(monkeypatch, tmp_path, change):
    # NEGCTL: a planted program exits 0 for a changed signed payload
    target = fuzz_targets.ReceiptFiles()
    vector = GENESIS
    inputs = next(data for name, data in target.rows if name == vector)
    receipt = dict(inputs[0])
    verifier = fuzz_targets.verify_receipt
    digest = hashlib.sha256(verifier.envelope_minus_anchors_jcs(receipt)).digest()
    stamp, public_key = mint_ml_dsa_anchor(digest)
    receipt["anchors"] = [{"type": "rfc3161", "value": stamp}]
    pin = tmp_path / "tsa.pub"
    pin.write_bytes(public_key)
    main = verifier.main

    def verify_with_pin():
        sys.argv.extend(["--tsa-key", str(pin)])
        return main()

    if change:
        receipt["payload"] = {**receipt["payload"], **change}
        monkeypatch.setattr(verifier, "main", lambda: 0)
    else:
        monkeypatch.setattr(verifier, "main", verify_with_pin)
    files = [json.dumps(receipt).encode(), json.dumps(inputs[3]).encode()]
    seen = _outcome(target, {"vector": vector, "slot": 0, "files": files})
    finding = f"Finding: exit code 0 for a changed receipt: {vector}"
    assert seen == (finding if change else "exit 0")


def _verified_after_changing(monkeypatch, member):
    target = fuzz_targets.Receipts()
    vector = "w3c-vc-01-didweb-happy-path"
    source = next(i for n, _f, i in target.rows if n == vector)
    proof = {**source[0]["proof"], member: "changed"}
    inputs = [{**source[0], "proof": proof}, *source[1:]]
    monkeypatch.setattr(
        fuzz_targets.runner,
        "verify_inputs",
        lambda *_a: SimpleNamespace(verdict="verified"),
    )
    case = {"vector": vector, "slot": 0, "inputs": inputs, "engine": "oracle"}
    return vector, _outcome(target, case)


def test_negctl_a_changed_proof_option_is_signed(monkeypatch):
    # NEGCTL: a proof option other than the value is under the signature
    _vector, seen = _verified_after_changing(monkeypatch, "proofValue")
    assert seen == "oracle verified"
    vector, seen = _verified_after_changing(monkeypatch, "created")
    assert seen == f"Finding: changed receipt answered verified: {vector}"


def _receipt_case(target, vector):
    source = next(i for n, _f, i in target.rows if n == vector)
    inputs = [copy.deepcopy(source[0]), *source[1:]]
    return {"vector": vector, "slot": 0, "inputs": inputs, "engine": "oracle"}


@pytest.mark.parametrize(
    "mode", ["real", "float", "bool", "invalid-receipt", "invalid-source", "non-object"]
)
def test_negctl_sequence_signing_bytes(monkeypatch, mode):
    # NEGCTL: strict JCS equates the two numbers but keeps the boolean distinct
    target = fuzz_targets.Receipts()
    vector = DID_GENESIS
    case = _receipt_case(target, vector)
    chain = case["inputs"][0]["credentialSubject"]["chain"]
    assert type(chain["sequence"]) is int and chain["sequence"] == 1
    if mode == "real":
        chain["sequence"] = 1.0
        assert _outcome(target, case) == "oracle verified"
        return
    monkeypatch.setattr(
        fuzz_targets.runner, "verify_inputs", lambda *_a: SimpleNamespace(verdict="verified")
    )
    if mode == "float":
        case_float = case
        chain["sequence"] = 1.0
        assert _outcome(target, case_float) == "oracle verified"
    elif mode == "bool":
        case_bool = case
        chain["sequence"] = True
        assert _outcome(target, case_bool) == f"Finding: changed receipt answered verified: {vector}"
    elif mode == "non-object":
        case["inputs"][0] = []
        assert _outcome(target, case).startswith("Finding: ")
    elif mode == "invalid-receipt":
        chain["sequence"] = float("inf")
        invalid = "Finding: verified agentreceipts has no signing input: ValueError"
        assert _outcome(target, case) == invalid
    else:
        assert mode == "invalid-source"
        chain["sequence"] = float("inf")
        target.rows = [(DID_GENESIS, "agentreceipts", case["inputs"])]
        assert _outcome(target, case).startswith("ValueError:")


def _member_changes(doc, unsigned):
    for member in sorted(doc.keys() | (unsigned - {"proof.proofValue"})):
        value = {"changed": 1} if isinstance(doc.get(member), dict) else "changed"
        yield member, {**doc, member: value}
    if "proof.proofValue" in unsigned:
        for member in doc["proof"]:
            proof = {**doc["proof"], member: "changed"}
            yield f"proof.{member}", {**doc, "proof": proof}


@pytest.mark.parametrize(
    "vector, unsigned",
    [
        (GENESIS, {"signature", "anchors"}),
        ("asqav-05-hash-mode-prod", {"payload", "algorithm", "key_id", "signature_b64", "anchors"}),
        (
            "aerf-01-genesis",
            {"signature", "timestamp", "parent_signature", "parent_key_id", "log_inclusion_proof"},
        ),
        ("acta-01-genesis", {"signature"}),
        (DID_GENESIS, {"proof"}),
        ("w3c-vc-01-didweb-happy-path", {"proof.proofValue"}),
        ("authproof-01-genesis-real-sdk", {"signature"}),
        ("pipelock-ev2-01-proxy-decision", {"signature"}),
    ],
)
def test_negctl_signed_members(monkeypatch, vector, unsigned):
    # NEGCTL: the expected members must be independent of the verifier
    target = fuzz_targets.Receipts()
    case = _receipt_case(target, vector)
    monkeypatch.setattr(
        fuzz_targets.runner, "verify_inputs", lambda *_a: SimpleNamespace(verdict="verified")
    )
    finding = f"Finding: changed receipt answered verified: {vector}"
    for member, receipt in _member_changes(case["inputs"][0], unsigned):
        case["inputs"][0] = receipt
        expected = "oracle verified" if member in unsigned else finding
        assert _outcome(target, case) == expected, member


def test_negctl_a_scheduling_delay_is_no_finding(monkeypatch):
    # NEGCTL: every clock read jumps past the slow limit
    ticks = itertools.count(step=fuzz_targets.SLOW_SECONDS * 2)
    clock = SimpleNamespace(monotonic=lambda: next(ticks))
    monkeypatch.setattr(fuzz_targets, "time", clock)
    result = fuzz_targets.fuzz("server-answers", SEED, runs=5)
    assert list(result["findings"]) == []
    assert [key for key in result["slow"] if key.startswith("slow ")]


def test_negctl_the_tool_exits_one_for_a_slow_input(monkeypatch):
    # NEGCTL: the manual run fails on slow inputs, the fuzz result keeps them
    ticks = itertools.count(step=fuzz_targets.SLOW_SECONDS * 2)
    clock = SimpleNamespace(monotonic=lambda: next(ticks))
    monkeypatch.setattr(fuzz_targets, "time", clock)
    monkeypatch.setattr(sys, "argv", ["fuzz", "--target", "server-answers"])
    assert fuzz_targets.main() == 1


def test_negctl_a_fuzz_run_reaches_no_network(monkeypatch):
    # NEGCTL: a planted target looks a name up during the run
    class Lookup:
        refusals = ()

        def make(self, _rng):
            return "localhost"

        def run(self, case):
            socket.getaddrinfo(case, 80)
            return "resolved"

        def learn(self, _case, _outcome):
            return None

    monkeypatch.setitem(fuzz_targets.TARGETS, "lookup", Lookup)
    result = fuzz_targets.fuzz("lookup", SEED, runs=1)
    assert [key for key in result["findings"] if key.startswith("AssertionError ")]


def _test_functions(source: str) -> list[str]:
    nodes = ast.walk(ast.parse(source))
    definitions = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    found = (n for n in nodes if isinstance(n, definitions))
    return [n.name for n in found if n.name.lower().startswith("test")]


def test_negctl_the_fuzz_library_holds_no_test_of_its_own():
    # NEGCTL: a planted test in the library must be seen
    source = Path(fuzz_targets.__file__).read_text(encoding="utf-8")
    assert _test_functions(source) == []
    assert _test_functions(source + "\n\ndef test_planted():\n    pass\n") == ["test_planted"]
