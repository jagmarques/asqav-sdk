# Copyright 2026 Asqav
# SPDX-License-Identifier: Apache-2.0
"""Malformed receipts, keys and packs end in a verdict, never in a traceback."""

from __future__ import annotations

import copy
import io
import json
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from asqav import verify_receipt_offline
from asqav.client import SignedActionResponse
from asqav.counterparty import compute_counterparty_binding, verify_counterparty_binding
from asqav.replay import FIRST_RECEIPT_SEED, _build_timeline, _canonical_hash, _verify_hash_chain
from asqav.verifier import pack_verify, verify_receipt
from asqav.verifier.oracle import runner

VECTORS = Path(__file__).resolve().parents[2] / "verifier" / "conformance-vectors"
ROWS = {Path(r["dir"]).name: r for r in json.loads((VECTORS / "manifest.json").read_text())}
LONE = chr(0xD800)
RECEIPT, KEYS = 0, 3


def _inputs(name):
    row = ROWS[name]
    return copy.deepcopy(list(runner.load_inputs(VECTORS / row["dir"], row["format"])))


def _put(doc, path, value):
    for step in path[:-1]:
        doc = doc[step]
    doc[path[-1]] = value


def _answer(engine, *args):
    try:
        return engine(*args)
    except Exception as exc:
        pytest.fail(f"{type(exc).__name__} instead of a verdict: {exc!a}")


@pytest.mark.parametrize(
    "name, slot, path, value",
    [
        ("asqav-39-malformed-type", KEYS, ("keys", 0, "status"), 1.5),
        ("asqav-39-malformed-type", KEYS, ("keys", 0, "public_key"), "0"),
        ("asqav-39-malformed-type", KEYS, ("keys", 0, "public_key"), LONE),
        ("asqav-41-hash-unrecognised-version", RECEIPT, ("action_id",), LONE),
        ("asqav-41-hash-unrecognised-version", RECEIPT, ("v",), float("inf")),
        ("aerf-up-05-impact-no-parent-sig", RECEIPT, ("pdp_key_id",), [[]]),
        ("aerf-01-genesis", RECEIPT, ("key_id",), []),
        ("aerf-01-genesis", KEYS, (), 1.5),
        ("acta-01-genesis", RECEIPT, ("payload", "issuer_id"), float("nan")),
        ("acta-01-genesis", RECEIPT, ("payload", "action_ref"), LONE),
        ("acta-01-genesis", KEYS, ("keys",), "0"),
        ("acta-01-genesis", KEYS, ("keys",), True),
        ("acta-01-genesis", KEYS, ("keys",), [None]),
        ("acta-01-genesis", KEYS, (), "x"),
        ("acta-01-genesis", KEYS, ("keys", 0, "x"), "0"),
        ("acta-01-genesis", KEYS, ("keys", 0, "x"), LONE),
        ("acta-01-genesis", KEYS, ("keys", 0, "x"), None),
        ("pipelock-ev2-01-proxy-decision", RECEIPT, ("payload",), float("inf")),
        ("pipelock-ev2-01-proxy-decision", RECEIPT, ("payload_kind",), []),
        ("pipelock-ev2-01-proxy-decision", RECEIPT, ("signature", "signer_key_id"), []),
        ("pipelock-ev2-01-proxy-decision", KEYS, (), "x"),
        ("agentreceipts-up-04-truncated-proof-value", RECEIPT, ("issuer",), LONE),
        (
            "agentreceipts-up-04-truncated-proof-value",
            RECEIPT,
            ("proof", "verificationMethod"),
            1.5,
        ),
        ("agentreceipts-up-04-truncated-proof-value", RECEIPT, ("credentialSubject", "chain"), "x"),
        ("agentreceipts-up-04-truncated-proof-value", RECEIPT, ("credentialSubject", "chain"), -1),
        ("agentreceipts-up-04-truncated-proof-value", KEYS, (), -1),
        ("authproof-01-genesis-real-sdk", RECEIPT, ("operatorInstructions",), LONE),
    ],
)
def test_oracle_answers_unverified(name, slot, path, value):
    inputs = _inputs(name)
    if path:
        _put(inputs[slot], path, value)
    else:
        inputs[slot] = value
    assert _answer(runner.verify_inputs, *inputs).verdict == "unverified"


@pytest.mark.parametrize(
    "slot, path, value",
    [
        (RECEIPT, ("payload", "action_ref"), LONE),
        (RECEIPT, ("payload", "action_ref"), chr(0xDFFF)),
        (RECEIPT, ("payload", LONE), "x"),
        (KEYS, ("keys", 0, "public_key"), "0"),
        (KEYS, ("keys", 0, "status"), 1.5),
    ],
)
def test_standalone_answers_unverified(slot, path, value):
    inputs = _inputs("asqav-39-malformed-type")
    _put(inputs[slot], path, value)
    result = _answer(verify_receipt.run_structured, inputs[RECEIPT], inputs[KEYS])
    assert result["verdict"] == "unverified"


@pytest.mark.parametrize(
    "path, value",
    [((LONE,), "x"), (("agent_name",), LONE), (("note",), float("nan"))],
)
def test_a_member_beside_the_payload_is_refused_too(path, value):
    inputs = _inputs("asqav-39-malformed-type")
    _put(inputs[RECEIPT], path, value)
    result = _answer(verify_receipt.run_structured, inputs[RECEIPT], inputs[KEYS])
    assert (result["failure_class"], result["kid"], result["alg"]) == ("unverifiable", None, None)
    assert _answer(verify_receipt.run, inputs[RECEIPT], inputs[KEYS], None) == 2


@pytest.mark.parametrize("member", ["alg", "status"])
def test_printed_form_escapes_key_text_without_utf8_form(member, capsys):
    inputs = _inputs("asqav-39-malformed-type")
    inputs[KEYS]["keys"][0][member] = LONE
    assert _answer(verify_receipt.run, inputs[RECEIPT], inputs[KEYS], None) == 1
    assert "\\ud800" in capsys.readouterr().out


def test_stdin_that_is_not_utf8_is_a_readable_error(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["verify", "--offline", "--receipt", "-", "--jwks", "unused"])
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(b"{\xff}"), encoding="utf-8"))
    assert _answer(verify_receipt.main) == 2
    assert "not valid UTF-8" in capsys.readouterr().err


@pytest.mark.parametrize("predecessor", ["x", 5, []])
def test_offline_answers_on_a_predecessor_that_is_no_object(predecessor):
    receipt, _, _, keys = _inputs("asqav-03-chain-link")
    result = _answer(lambda: verify_receipt_offline(receipt, keys, predecessor=predecessor))
    assert result["verdict"] == "unverified"


def _action(index, payload):
    return SignedActionResponse(
        signature_id=f"sid_{index}", agent_id="a", action_id=f"act_{index}", action_type="api:call",
        payload=payload, algorithm="ML-DSA-65", signed_at=float(index), signature_preview="",
        verification_url="",
    )


@pytest.mark.parametrize("broken", [0, 1, 2])
def test_a_record_without_a_hash_breaks_itself_and_its_successor(broken):
    actions = [_action(i, {"text": LONE if i == broken else "x"}) for i in range(3)]
    timeline = _answer(_build_timeline, "a", "s", actions)
    expected = [i not in (broken, broken + 1) for i in range(3)]
    reason = f"record {broken} has no canonical form, so its hash and the link to it cannot be checked"
    for _ in range(2):
        assert [s.chain_valid for s in timeline.steps] == expected
        assert [s.chain_error for s in timeline.steps] == [reason if i == broken else None for i in range(3)]
        assert timeline.chain_integrity is False
        assert _answer(timeline.verify_chain) is False


def test_the_binding_note_is_the_shared_one():
    from asqav._sdk_constants import SDK_CONSTANTS

    signature = {"alg": "Ed25519", "kid": "k", "sig": "AA=="}
    origin = {"payload": {"action_id": "o"}, "signature": signature}
    binding = compute_counterparty_binding(origin).to_wire()
    ack = {"payload": {"counterparty_binding": binding, "extra": LONE}}
    note = verify_counterparty_binding(ack, origin).note
    assert note == SDK_CONSTANTS.get("UNCOVERED_TEXT_NOTE")


# NEGCTL: the same acknowledgment with whole text carries no note
@pytest.mark.parametrize("text, note", [(LONE, True), ("x", False)])
def test_a_binding_notes_text_its_hash_does_not_cover(text, note):
    origin = {"payload": {"action_id": "o"}, "signature": {"alg": "Ed25519", "kid": "k", "sig": "AA=="}}
    binding = {k: v for k, v in asdict(compute_counterparty_binding(origin)).items() if v is not None}
    ack = {"payload": {"counterparty_binding": binding, "extra": [text]}, "signature": {"kid": "b"}}
    result = _answer(verify_counterparty_binding, ack, origin)
    assert (result.label, "does not cover it" in (getattr(result, "note", None) or "")) == ("matches", note)


def test_pack_entries_with_a_list_as_predecessor_are_a_fork():
    entries = [{"payload": {"agent_id": "a", "previousReceiptHash": []}, "signature_id": {}}] * 2
    issues = _answer(pack_verify.chain_issues, entries, dict(enumerate(entries)), {})
    assert [len(issues[i]) for i in (0, 1)] == [2, 2]


# NEGCTL: all whole-text payloads return [True, True, True]
@pytest.mark.parametrize("broken", [0, 1, 2, None])
def test_hash_chain_flags_record_without_canonical_form_and_successor(broken):
    sigs = []
    prev = FIRST_RECEIPT_SEED
    for i in range(3):
        sig = {
            "signature_id": f"sid_{i}",
            "action_type": "api:call",
            "payload": {"text": "x"},
            "signed_at": float(i),
            "previousReceiptHash": prev,
        }
        prev = _canonical_hash(
            {
                "signature_id": sig["signature_id"],
                "action_type": sig["action_type"],
                "context": sig["payload"],
                "timestamp": sig["signed_at"],
                "previousReceiptHash": prev,
            }
        )
        sigs.append(sig)
    if broken is not None:
        sigs[broken]["payload"] = {"text": LONE}
    results = _answer(_verify_hash_chain, sigs)
    if broken is None:
        assert results == [True, True, True]
    else:
        assert results == [i < broken for i in range(3)]


# NEGCTL: whole signed envelopes verify with compliance_chain_valid True
@pytest.mark.parametrize("broken", [0, 1, 2, None])
def test_envelope_without_a_hash_breaks_itself_and_its_successor(broken):
    actions = [_action(i, {"text": "x"}) for i in range(3)]
    envelopes = [
        {
            "payload": {"text": LONE if i == broken else "x", "seq": i},
            "signature": {"alg": "Ed25519", "sig": "AA=="},
        }
        for i in range(3)
    ]
    timeline = _answer(
        lambda: _build_timeline("a", "s", actions, signed_envelopes=envelopes)
    )
    if broken is None:
        assert [s.chain_valid for s in timeline.steps] == [True, True, True]
        assert [s.chain_error for s in timeline.steps] == [None, None, None]
        assert timeline.chain_integrity is True
        assert timeline.compliance_chain_valid is True
        assert _answer(timeline.verify_chain) is True
        assert timeline.compliance_chain_valid is True
    else:
        expected = [i not in (broken, broken + 1) for i in range(3)]
        reason = (
            f"record {broken} has no canonical form, "
            "so its hash and the link to it cannot be checked"
        )
        for _ in range(2):
            assert [s.chain_valid for s in timeline.steps] == expected
            assert [s.chain_error for s in timeline.steps] == [
                reason if i == broken else None for i in range(3)
            ]
            assert timeline.chain_integrity is False
            assert timeline.compliance_chain_valid is False
            assert _answer(timeline.verify_chain) is False


def test_pack_group_key_keeps_mixed_wire_types_apart():
    entries = [
        {"payload": {"agent_id": "a", "previousReceiptHash": []}, "signature_id": 5},
        {"payload": {"agent_id": "a", "previousReceiptHash": "[]"}, "signature_id": "5"},
    ]
    issues = _answer(pack_verify.chain_issues, entries, dict(enumerate(entries)), {})
    assert issues == {}
    # NEGCTL: two entries with identical integer signature_id still collide
    same_id = [
        {"payload": {"agent_id": "a", "previousReceiptHash": "h0"}, "signature_id": 5},
        {"payload": {"agent_id": "a", "previousReceiptHash": "h1"}, "signature_id": 5},
    ]
    dup = _answer(pack_verify.chain_issues, same_id, dict(enumerate(same_id)), {})
    assert sorted(dup) == [0, 1]
    assert dup == {i: ["duplicate entry: signature_id 5"] for i in (0, 1)}


# json.dumps in _group_key raises RecursionError on the deep one.
# NEGCTL: a shallow list still groups the two entries.
@pytest.mark.parametrize("depth, grouped", [(100_000, []), (3, [0, 1])])
def test_a_pack_member_nested_too_deep_is_an_invalid_pack(depth, grouped):
    deep = []
    for _ in range(depth):
        deep = [deep]
    entries = [
        {"payload": {"agent_id": "a", "previousReceiptHash": [deep]}, "signature_id": [deep]}
        for _ in range(2)
    ]
    report = _answer(pack_verify.verify_pack, {"receipts": entries})
    assert (report["status"], len(report["receipts"])) == ("invalid", 2)
    issues = _answer(pack_verify.chain_issues, entries, dict(enumerate(entries)), {})
    assert sorted(issues) == grouped


def test_pack_group_key_keeps_member_order_apart():
    one, other = {"a": 1, "b": 2}, {"b": 2, "a": 1}
    entries = [
        {"payload": {"agent_id": "a", "previousReceiptHash": h}, "signature_id": h}
        for h in (one, other)
    ]
    assert _answer(pack_verify.chain_issues, entries, dict(enumerate(entries)), {}) == {}
    # NEGCTL: the same member order in both entries is a fork and a duplicate
    same = [entries[0], {"payload": dict(entries[0]["payload"]), "signature_id": dict(one)}]
    reasons = [
        "chain: fork, two receipts of a share a predecessor",
        'duplicate entry: signature_id {"a": 1, "b": 2}',
    ]
    assert _answer(pack_verify.chain_issues, same, dict(enumerate(same)), {}) == {
        0: reasons, 1: reasons,
    }
