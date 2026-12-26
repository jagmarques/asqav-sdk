"""Anchor-binding, clock-skew, and signed-expiry axis parity, Python half.

One JSON table drives the Python and TypeScript axis implementations, so
a rule that drifts in one language fails a suite. The TypeScript half lives in
typescript/tests/verifier-axis-parity.test.ts and reads the same file.
"""

from __future__ import annotations

import base64
import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import asqav
from asqav import strict_json
from asqav.verifier.oracle import ADAPTERS
from asqav.verifier.oracle.core import MAX_NESTING_DEPTH as ORACLE_MAX_NESTING_DEPTH
from asqav.verifier.oracle.core import verify as oracle_verify
from asqav.verifier.verify_receipt import (
    SKEW_BOUND_SECONDS,
    check_anchors,
    check_counterparty_binding,
    check_expiry,
    check_skew,
    envelope_minus_anchors_jcs,
    normalise_envelope,
    run_structured,
)

CASES_FILE = Path(__file__).parent.parent.parent / "verifier" / "axis-parity-cases.json"
TABLE = json.loads(CASES_FILE.read_text())
PIPELOCK_VECTOR = (
    CASES_FILE.parent / "conformance-vectors" / "pipelock-ev2-01-proxy-decision"
)


    # A table that silently empties would make every case below vacuous.
def test_table_is_populated() -> None:
    assert len(TABLE["anchors"]) >= 25, f"only {len(TABLE['anchors'])} anchor cases"
    assert len(TABLE["skew"]) >= 15, f"only {len(TABLE['skew'])} skew cases"
    assert len(TABLE["expiry"]) >= 15, f"only {len(TABLE['expiry'])} expiry cases"
    # A table of only-PASS or only-FAIL cases cannot tell a working axis from a
    # stuck one, so both directions have to be present.
    outcomes = {c["expect"]["result"] for c in TABLE["expiry"]}
    assert outcomes == {"PASS", "FAIL"}, outcomes


    # The limits are part of the contract the other language mirrors.
def test_bounds_match_the_table() -> None:
    assert SKEW_BOUND_SECONDS == 300
    assert ORACLE_MAX_NESTING_DEPTH == 200


NESTING = TABLE["nesting_depth"]
CP_CASES = NESTING["counterparty"]["cases"]


def test_nesting_depth_table_is_populated_and_two_sided() -> None:
    outcomes = {c["expect"]["structure"] for c in NESTING["cases"]}
    assert outcomes == {"PASS", "FAIL"}, outcomes
    decimal = {any(ch in c["leaf"] for ch in ".eE") for c in NESTING["cases"]}
    assert decimal == {True, False}, "needs both decimal and integer leaves"


# loads gives plain floats, loads_profile wraps each decimal in a RawFloat
# like the TS parser. Both must answer the table the same way
@pytest.mark.parametrize("parser", [strict_json.loads, strict_json.loads_profile])
@pytest.mark.parametrize("case", NESTING["cases"], ids=[c["name"] for c in NESTING["cases"]])
def test_nesting_depth_case(case: dict[str, Any], parser: Callable[[str], Any]) -> None:
    base = json.dumps(NESTING["envelope"], separators=(",", ":"))[:-1]
    text = (
        f'{base},"junk":' + '{"n":' * case["wrappers"]
        + '{"leaf":' + case["leaf"] + "}" + "}" * case["wrappers"] + "}"
    )
    receipt = parser(text)
    result = oracle_verify(receipt, ADAPTERS, key_provider=NESTING["jwks"])
    structure = next(a for a in result.axes if a.axis == "structure")
    assert structure.result == case["expect"]["structure"], case["name"]
    if case["expect"]["structure"] == "FAIL":
        assert result.verdict == case["expect"]["verdict"], case["name"]
        assert result.failure_class == case["expect"]["failure_class"], case["name"]
        assert len(result.axes) == 1, case["name"]
        assert structure.note == case["expect"]["note"], case["name"]


def _originator_text(case: dict[str, Any]) -> str:
    env = NESTING["counterparty"]["envelope"]
    payload = json.dumps(env["payload"], separators=(",", ":"))[:-1]
    payload += (
        ',"junk":' + '{"n":' * case["wrappers"]
        + '{"leaf":' + case["leaf"] + "}" + "}" * case["wrappers"] + "}"
    )
    sig = json.dumps(env["signature"], separators=(",", ":"))
    return str('{"payload":' + payload + ',"signature":' + sig + "}")


# The counterparty binding hashes the originating envelope under its own 200 cap
@pytest.mark.parametrize("parser", [strict_json.loads, strict_json.loads_profile])
@pytest.mark.parametrize("case", CP_CASES, ids=[c["name"] for c in CP_CASES])
def test_nesting_depth_counterparty_case(
    case: dict[str, Any], parser: Callable[[str], Any]
) -> None:
    payload = json.loads(json.dumps(NESTING["counterparty"]["payload"]))
    payload["counterparty_binding"]["envelope_hash"] = case["envelope_hash"]
    result, note = check_counterparty_binding(payload, parser(_originator_text(case)))
    assert result == case["expect"]["result"], f"{case['name']}: {note}"
    assert case["expect"]["note_contains"] in note, case["name"]


def test_nesting_depth_profile_parser_wraps_decimals() -> None:
    """The table's RawFloat arm is real, and the wrapper is a scalar float."""
    leaf = strict_json.loads_profile('{"leaf":1.5}')["leaf"]
    assert isinstance(leaf, strict_json.RawFloat)
    assert isinstance(leaf, float)
    assert not isinstance(leaf, (dict, list))
    assert type(strict_json.loads('{"leaf":1.5}')["leaf"]) is float


@pytest.mark.parametrize("case", TABLE["anchors"], ids=[c["name"] for c in TABLE["anchors"]])
def test_anchor_case(case: dict) -> None:
    result, note = check_anchors(case["envelope"])
    assert result == case["expect"]["result"], f"{case['name']}: note {note}"
    # The digest in the note is the JCS of the envelope minus anchors, so an exact
    # match also proves the two canonicalisers agree byte for byte.
    assert note == case["expect"]["note"], case["name"]


@pytest.mark.parametrize("case", TABLE["skew"], ids=[c["name"] for c in TABLE["skew"]])
def test_skew_case(case: dict) -> None:
    result, note = check_skew(case["issued_at"])
    assert result == case["expect"]["result"], f"{case['name']}: note {note}"
    assert case["expect"]["note_contains"] in note, case["name"]


@pytest.mark.parametrize("case", TABLE["expiry"], ids=[c["name"] for c in TABLE["expiry"]])
def test_expiry_case(case: dict) -> None:
    result, note = check_expiry(case["payload"])
    assert result == case["expect"]["result"], f"{case['name']}: note {note}"
    assert case["expect"]["note_contains"] in note, f"{case['name']}: note {note}"


def test_expiry_reads_only_the_signed_bytes() -> None:
    """An expires_at outside the signed payload must not move the window.

    anchors and envelope keys are unsigned, so a lapsed receipt that carries a
    future expires_at beside its payload has to stay FAIL.
    """
    signed = {"expires_at": "2020-01-01T00:00:00Z"}
    assert check_expiry(signed)[0] == "FAIL"
    envelope = {
        "payload": dict(signed),
        "signature": {"alg": "ML-DSA-65", "kid": "k1", "sig": "AAAA"},
        "anchors": [],
        "expires_at": "2099-01-01T00:00:00Z",
    }
    axes = {a["name"]: a for a in run_structured(envelope, {"keys": []}, None)["axes"]}
    assert axes["expiry"]["result"] == "FAIL", axes["expiry"]


    # The reference pipelock receipt with this case's chain_prev_hash substituted.
def _pipelock_receipt(case: dict) -> dict:
    doc = json.loads((PIPELOCK_VECTOR / "receipt.json").read_text())
    if case.get("omit"):
        doc.pop("chain_prev_hash", None)
    elif "value" in case:
        doc["chain_prev_hash"] = case["value"]
    return doc


@pytest.mark.parametrize(
    "case", TABLE["chain_prev_hash"], ids=[c["name"] for c in TABLE["chain_prev_hash"]]
)
def test_chain_prev_hash_case(case: dict) -> None:
    keys = json.loads((PIPELOCK_VECTOR / "keys.json").read_text())
    result = asqav.verify_receipt_offline(_pipelock_receipt(case), keys)
    axes = {a["name"]: a["result"] for a in result["axes"]}
    assert result["verdict"] == case["expect"]["verdict"], f"{case['name']}: axes {axes}"
    assert result["failure_class"] == case["expect"]["failure_class"], (
        f"{case['name']}: axes {axes}"
    )
    assert axes["chain"] == case["expect"]["chain"], f"{case['name']}: axes {axes}"
    assert axes["signature"] == case["expect"]["signature"], f"{case['name']}: axes {axes}"


def test_chain_prev_hash_table_discriminates() -> None:
    """Both a genesis PASS and a non-genesis SKIPPED have to be present.

    A one-outcome table cannot tell a working genesis rule from one that reads
    every value as an absent link.
    """
    chains = {c["expect"]["chain"] for c in TABLE["chain_prev_hash"]}
    assert chains == {"PASS", "SKIPPED"}, chains
    non_string = [
        c
        for c in TABLE["chain_prev_hash"]
        if "value" in c and not isinstance(c["value"], str) and c["value"] is not None
    ]
    assert len(non_string) >= 6, f"only {len(non_string)} non-string values"
    assert all(c["expect"]["chain"] == "SKIPPED" for c in non_string), non_string


@pytest.mark.parametrize("case", TABLE["normalise"], ids=[c["name"] for c in TABLE["normalise"]])
def test_normalise_case(case: dict) -> None:
    env = normalise_envelope(case["raw"])
    digest = hashlib.sha256(envelope_minus_anchors_jcs(env)).hexdigest()
    # The digest is the bytes the anchors axis binds, so an exact match proves both
    # halves normalise and canonicalise the same envelope.
    assert digest == case["expect"]["digest"], case["name"]
    assert check_anchors(env)[0] == case["expect"]["anchors_axis"], case["name"]


# --- Cases where the two languages legitimately disagree (criterion 446) ---

DIVERGENCE = TABLE["anchors_divergence"]


def test_divergence_table_is_populated_and_two_sided() -> None:
    """A one-sided table cannot tell a real divergence from a stuck axis."""
    assert len(DIVERGENCE) >= 2, DIVERGENCE
    assert {c["expect_python"]["result"] for c in DIVERGENCE} == {"FAIL", "PASS"}
    assert {c["expect_ts"]["result"] for c in DIVERGENCE} == {"SKIPPED"}


@pytest.mark.parametrize(
    "case", DIVERGENCE, ids=[c["name"] for c in DIVERGENCE]
)
def test_anchor_divergence_python_side(case: dict) -> None:
    """Python evaluates the token; the TS half of each case is asserted in
    typescript/tests/verifier-axis-parity.test.ts against the same rows."""
    keys = [base64.b64decode(case["trusted_tsa_key_b64"])]
    result, note = check_anchors(case["envelope"], trusted_tsa_keys=keys)
    assert result == case["expect_python"]["result"], f"{case['name']}: {note}"
    assert case["expect_python"]["note_contains"] in note, case["name"]
    # The divergence itself: TS cannot reach this verdict at all.
    assert result != case["expect_ts"]["result"], case["name"]


def _refusal_code(case: dict[str, Any], parser: Callable[[str], Any], part: str) -> dict[str, Any]:
    envelope = json.dumps(NESTING["envelope"])
    changed = parser(f'{envelope[:-1]},"junk":{case["junk"]}}}')
    receipt = changed if part == "receipt" else parser(envelope)
    result = oracle_verify(
        receipt, ADAPTERS, key_provider=NESTING["jwks"],
        predecessor=changed if part == "predecessor" else None,
    )
    structure = next(a for a in result.axes if a.axis == "structure")
    names = [n for n in ("lone surrogate", "finite") if n in structure.note]
    return {
        "structure": structure.result, "verdict": result.verdict,
        "failure_class": result.failure_class, "names": names[0] if names else None,
    }


# The wording is each verifier's own, the codes are not
@pytest.mark.parametrize("parser", [json.loads, strict_json.loads_profile])
@pytest.mark.parametrize("part", ["receipt", "predecessor"])
def test_refusal_codes(part: str, parser: Callable[[str], Any]) -> None:
    rows = TABLE["refusal_codes"]
    assert [_refusal_code(c, parser, part) for c in rows] == [c["expect"] for c in rows]
    # NEGCTL: the junk spelled out in a string is whole text and passes
    spelled = [{**c, "junk": json.dumps(c["junk"])} for c in rows]
    assert {_refusal_code(c, parser, part)["structure"] for c in spelled} == {"PASS"}


def test_unknown_kid_codes() -> None:
    table = TABLE["unknown_kid"]
    vector = CASES_FILE.parent / "conformance-vectors" / table["vector"]
    receipt, jwks = (json.loads((vector / n).read_text()) for n in ("receipt.json", "jwks.json"))
    jwks["keys"][0]["agent_id"] = receipt["payload"]["agent_id"]

    def codes(kid: str | None) -> dict[str, Any]:
        receipt["signature"]["kid"] = kid
        result = oracle_verify(receipt, ADAPTERS, key_provider=jwks)
        outer = next(a for a in result.axes if a.axis == "outer_copies")
        listed = outer.note.partition("not signed, do not rely on: ")[2].partition(";")[0]
        return {
            "verdict": result.verdict, "failure_class": result.failure_class,
            "outer_copies": outer.result, "listed": listed.split(", ") if listed else [],
        }

    assert [codes(c["kid"]) for c in table["cases"]] == [c["expect"] for c in table["cases"]]
    # NEGCTL: once the key set publishes the unknown kid, it is not listed
    jwks["keys"][0]["kid"] = "key_unknown"
    assert codes("key_unknown")["listed"] == []
