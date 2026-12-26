# Copyright 2026 Asqav
# SPDX-License-Identifier: Apache-2.0
"""A name or a member no signature covers never reads as a checked fact."""
from __future__ import annotations

import base64
import copy
import json
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from asqav.verifier import verify_receipt as vr
from asqav.verifier.oracle import runner
from asqav.verifier.oracle.adapters.asqav_native import AsqavNativeAdapter

VECTORS = Path(__file__).resolve().parents[2] / "verifier" / "conformance-vectors"


def _b64(raw):
    return base64.b64encode(raw).decode()


def _signed():
    folder = VECTORS / "asqav-01-genesis-permit"
    doc = json.loads((folder / "receipt.json").read_text())
    jwks = json.loads((folder / "jwks.json").read_text())
    key = Ed25519PrivateKey.generate()
    public = key.public_key().public_bytes_raw()
    doc["payload"]["agent_id"] = "agt_names"
    entry = {**jwks["keys"][0], "kid": "key_one", "alg": "Ed25519", "public_key": _b64(public),
             "agent_id": "agt_names", "issuer_id": doc["payload"]["issuer_id"]}
    other = Ed25519PrivateKey.generate().public_key().public_bytes_raw()
    sibling = {**entry, "kid": "key_two", "public_key": _b64(other), "agent_id": "agt_other"}
    doc["signature"] = {"alg": "Ed25519", "kid": "key_one", "sig": _b64(key.sign(vr.canonical_json(doc["payload"])))}
    return doc, {"keys": [entry, sibling]}


def _outer(result):
    return next(a for a in result["axes"] if a["name"] == "outer_copies")


@pytest.mark.parametrize("member, value", [
    ("kid", 5),
    ("alg", "nonsense"), ("alg", "ML-DSA-65"), ("alg", 5),
])
def test_standalone_refuses_a_name_that_is_not_the_verifying_key(member, value, capsys):
    doc, jwks = _signed()
    doc["signature"][member] = value
    result = vr.run_structured(doc, jwks)
    assert (result["verdict"], result["failure_class"]) == ("unverified", "invalid")
    assert result[member] != value
    vr.run(doc, jwks, None)
    assert f"signature.{member}:   {value}\n" not in capsys.readouterr().out


def _thumbprinted():
    doc, jwks = _signed()
    entry = jwks["keys"][0]
    key = Ed25519PrivateKey.generate()
    public = key.public_key().public_bytes_raw()
    entry["public_key"] = _b64(public)
    entry["key_thumbprint"] = vr.thumbprint_for_key(alg="Ed25519", public_key=public)
    doc["payload"]["key_thumbprint"] = entry["key_thumbprint"]
    doc["signature"]["sig"] = _b64(key.sign(vr.canonical_json(doc["payload"])))
    return doc, jwks


def test_a_kid_that_names_another_published_key_fails():
    doc, jwks = _signed()
    doc["signature"]["kid"] = "key_two"
    result = vr.run_structured(doc, jwks)
    assert (result["verdict"], result["failure_class"]) == ("unverified", "invalid")
    assert _outer(result)["result"] == "FAIL"
    assert runner.verify_inputs(doc, None, None, jwks).verdict == "unverified"


def test_a_signed_thumbprint_does_not_hide_a_kid_of_another_key():
    doc, jwks = _thumbprinted()
    seen = []
    for kid in ("key_one", "key_two"):
        doc["signature"]["kid"] = kid
        axes = {a.axis: a.result for a in runner.verify_inputs(copy.deepcopy(doc), None, None, jwks).axes}
        seen.append((axes["signature"], axes["outer_copies"]))
    assert seen == [("PASS", "PASS"), ("PASS", "FAIL")]
    # NEGCTL: a second kid of the verifying key is accepted
    jwks["keys"][1]["public_key"] = jwks["keys"][0]["public_key"]
    doc["signature"]["kid"] = "key_two"
    axes = {a.axis: a.result for a in runner.verify_inputs(doc, None, None, jwks).axes}
    assert (axes["signature"], axes["outer_copies"]) == ("PASS", "PASS")


def test_the_standalone_kid_note_is_the_shared_one():
    from asqav._sdk_constants import SDK_CONSTANTS

    assert vr._KID_NOT_COVERED == SDK_CONSTANTS["KID_NOT_COVERED_NOTE"]


UNKNOWN_KID = (
    "not signed, do not rely on: signature.kid; "
    "signature.kid is missing or names no published key, and the signature does not cover it"
)


@pytest.mark.parametrize("value", ["key_unknown", "", None])
def test_a_kid_that_names_no_published_key_is_listed_and_never_reported(value, capsys):
    doc, jwks = _signed()
    doc["signature"]["kid"] = value
    result = vr.run_structured(doc, jwks)
    assert (_outer(result)["note"], result["kid"]) == (UNKNOWN_KID, "key_one")
    vr.run(doc, jwks, None)
    assert "signature.kid:   key_one\n" in capsys.readouterr().out
    axes = {a.axis: a.note for a in runner.verify_inputs(doc, None, None, jwks).axes}
    assert axes["outer_copies"] == UNKNOWN_KID
    jwks["keys"][0]["status"] = "revoked"
    assert vr.run_structured(doc, jwks)["verdict"] == "unverified"
    assert runner.verify_inputs(doc, None, None, jwks).verdict == "unverified"


def test_a_null_algorithm_is_a_mismatch():
    doc, jwks = _signed()
    doc["signature"]["alg"] = None
    assert _outer(vr.run_structured(doc, jwks))["result"] == "FAIL"
    assert runner.verify_inputs(doc, None, None, jwks).verdict == "unverified"


def test_a_null_algorithm_beside_a_flat_signature_is_a_mismatch():
    doc, jwks = _signed()
    doc["signature"], doc["algorithm"] = doc["signature"]["sig"], None
    assert _outer(vr.run_structured(doc, jwks))["result"] == "FAIL"
    # NEGCTL: the published algorithm name is accepted there
    doc["algorithm"] = "Ed25519"
    assert _outer(vr.run_structured(doc, jwks))["result"] == "PASS"


def test_unsigned_members_are_listed_in_code_point_order():
    doc = json.loads((VECTORS / "acta-01-genesis" / "receipt.json").read_text())
    doc.update({"\U0001f600": 1, "\ue000": 1})
    axes = {a.axis: a.note for a in runner.verify_inputs(doc, None, None, None).axes}
    assert axes.get("outer_copies") == "not signed, do not rely on: \ue000, \U0001f600"


@pytest.mark.parametrize("mark", ["\n", "\x85", "\u2028"])
@pytest.mark.parametrize("place", ["kid", "member"])
def test_receipt_text_cannot_add_a_printed_verdict_line(mark, place, capsys):
    doc, jwks = _signed()
    text = f"x{mark}  => verified"
    if place == "kid":
        doc["payload"]["action_id"] = "changed"
        doc["signature"]["kid"] = text
    else:
        doc[text] = "x"
    vr.run(doc, jwks, None)
    lines = capsys.readouterr().out.splitlines()
    assert len([line for line in lines if line.startswith("  =>")]) == 1


@pytest.mark.parametrize("value", [5])
def test_oracle_refuses_a_kid_that_is_no_text(value):
    doc, jwks = _signed()
    assert runner.verify_inputs(copy.deepcopy(doc), None, None, jwks).verdict == "verified"
    doc["signature"]["kid"] = value
    assert runner.verify_inputs(doc, None, None, jwks).verdict == "unverified"


@pytest.mark.parametrize("name", ["key_one", "issuer"])
def test_the_real_key_id_is_reported(name):
    doc, jwks = _signed()
    doc["signature"]["kid"] = doc["payload"]["issuer_id"] if name == "issuer" else name
    result = vr.run_structured(doc, jwks)
    assert (result["kid"], result["alg"], _outer(result)["result"]) == (
        "key_one", "Ed25519", "PASS",
    )


@pytest.mark.parametrize("claimed, published, verdict", [
    ("Ed25519", "EdDSA", "verified"), ("EdDSA", "Ed25519", "verified"), ("Ed25519", "ML-DSA-65", "unverified"),
])
def test_the_algorithm_name_matches_the_published_key(claimed, published, verdict):
    doc, jwks = _signed()
    doc["signature"]["alg"], jwks["keys"][0]["alg"] = claimed, published
    assert runner.verify_inputs(doc, None, None, jwks).verdict == verdict


def test_an_unverified_receipt_reports_no_key_as_fact(capsys):
    doc, jwks = _signed()
    doc["payload"]["action_id"] = "changed"
    result = vr.run_structured(doc, jwks)
    assert (result["kid"], result["alg"]) == (None, None)
    vr.run(doc, jwks, None)
    assert "signature.kid:   key_one (claimed by the receipt, not checked)" in capsys.readouterr().out


FLAT = {"v": 1, "mode": "hash", "hash": "00" * 32, "hash_algo": "sha256", "metadata": {},
        "server_timestamp": "2026-06-19T00:00:00Z", "action_id": "a", "agent_id": "b", "org_id": "c",
        "policy_digest": None, "policy_decision": "allow", "signature_b64": "AA=="}


@pytest.mark.parametrize("member", ["hash_algo", "metadata"])
@pytest.mark.parametrize("value", ["", 0, False, [], {}, None])
def test_an_empty_value_of_another_type_changes_the_signed_bytes(member, value):
    if FLAT[member] == value and type(FLAT[member]) is type(value):
        pytest.skip("the signed value itself")
    adapter = AsqavNativeAdapter()
    changed = {**FLAT, member: value}
    assert adapter.signing_input(changed) != adapter.signing_input(FLAT)
    if type(value) is not type(FLAT[member]):
        assert adapter.schema(changed)[0] == "FAIL"
    omitted = {k: v for k, v in FLAT.items() if k != member}
    assert adapter.signing_input(omitted) == adapter.signing_input(FLAT)


@pytest.mark.parametrize("name, path, note", [
    ("acta-01-genesis", ("extra",), "extra"),
    ("acta-01-genesis", ("signature", "extra"), "signature.extra"),
    ("aerf-01-genesis", ("timestamp",), "timestamp"),
    ("aerf-01-genesis", ("parent_key_id",), "parent_key_id"),
    ("agentreceipts-up-04-truncated-proof-value", ("proof", "extra"), "proof.extra"),
    ("pipelock-ev2-01-proxy-decision", ("signature", "extra"), "signature.extra"),
])
def test_other_formats_list_a_member_no_signature_covers(name, path, note):
    doc = json.loads((VECTORS / name / "receipt.json").read_text())
    node = doc if len(path) == 1 else doc[path[0]]
    node[path[-1]] = "x"
    axes = {a.axis: a for a in runner.verify_inputs(doc, None, None, None).axes}
    assert axes.get("outer_copies") is not None
    assert note in axes["outer_copies"].note.removeprefix("not signed, do not rely on: ").split(", ")


def test_verified_signer_reports_verified_alg_and_issuer_when_entry_omits_optional_fields(capsys):
    doc, jwks = _signed()
    jwks["keys"][0].pop("alg")
    result = vr.run_structured(doc, jwks)
    assert (result["kid"], result["alg"], _outer(result)["result"]) == ("key_one", "Ed25519", "PASS")
    vr.run(doc, jwks, None)
    assert "signature.alg:   Ed25519\n" in capsys.readouterr().out
    jwks["keys"][0].pop("kid")
    doc["signature"]["kid"] = doc["payload"]["issuer_id"]
    result_iss = vr.run_structured(doc, jwks)
    assert (result_iss["kid"], result_iss["alg"], _outer(result_iss)["result"]) == (
        doc["payload"]["issuer_id"], "Ed25519", "PASS",
    )
    # NEGCTL: an unverified receipt still reports None for kid and alg
    doc["payload"]["action_id"] = "tampered"
    bad = vr.run_structured(doc, jwks)
    assert (bad["kid"], bad["alg"]) == (None, None)
