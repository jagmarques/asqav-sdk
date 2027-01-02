"""Closed controls_evaluated key set and duplicate-nonce replay flag (435)."""

from __future__ import annotations

import pytest

from asqav.verifier.oracle.adapters.asqav_native import AsqavNativeAdapter
from asqav.verifier.verify_receipt import (
    MAX_NONCE_INDEX_ENTRIES,
    MAX_NONCE_LENGTH,
    check_nonce,
)
from tests.nonce_testkit import JWKS, OTHER_ACTION, signed_receipt


def _axis_results(adapter: AsqavNativeAdapter, doc: dict) -> dict:
    return {name: res for name, res, _note in adapter.extra_axes(doc, JWKS)}


def test_adapter_flags_duplicate_nonce_across_different_receipts() -> None:
    adapter = AsqavNativeAdapter()
    first = _axis_results(adapter, signed_receipt())
    second = _axis_results(adapter, signed_receipt(action_ref=OTHER_ACTION))
    assert first["nonce"] == "PASS"
    assert second["nonce"] == "FAIL"


def test_adapter_reverifying_the_identical_receipt_is_not_a_duplicate() -> None:
    adapter = AsqavNativeAdapter()
    first = _axis_results(adapter, signed_receipt())
    second = _axis_results(adapter, signed_receipt())
    assert first["nonce"] == "PASS"
    assert second["nonce"] == "PASS"
    # NEGCTL: the third receipt FAILs, so the first one did claim the nonce
    third = _axis_results(adapter, signed_receipt(action_ref=OTHER_ACTION))
    assert third["nonce"] == "FAIL"


def test_adapter_same_nonce_other_issuer_is_not_duplicate() -> None:
    adapter = AsqavNativeAdapter()
    a = signed_receipt()
    b = signed_receipt("foreign", issuer_id="org-2")
    assert _axis_results(adapter, a)["nonce"] == "PASS"
    assert _axis_results(adapter, b)["nonce"] == "PASS"
    # NEGCTL: the third receipt FAILs, so the second issuer claimed its own pair
    c = signed_receipt("foreign", issuer_id="org-2", action_ref=OTHER_ACTION)
    assert _axis_results(adapter, c)["nonce"] == "FAIL"


def test_adapter_schema_rejects_unknown_control_key() -> None:
    adapter = AsqavNativeAdapter()
    doc = signed_receipt()
    doc["payload"]["controls_evaluated"] = {"bogus": {}}
    res, note = adapter.schema(doc)
    assert res == "FAIL"
    assert "bogus" in note


@pytest.mark.parametrize(
    ("claims", "named"),
    [
        ({"nonce": 7}, "nonce is not a string"),
        ({"issuer_id": None}, "issuer_id is not a string"),
        ({"nonce": "n" * (MAX_NONCE_LENGTH + 1)}, "chars"),
        ({"issuer_id": "i" * (MAX_NONCE_LENGTH + 1)}, "chars"),
    ],
)
def test_untrusted_index_key_is_refused_out_of_the_index(claims, named) -> None:
    seen: set[str] = set()
    result, note = check_nonce({"nonce": "n", "issuer_id": "iss", **claims}, seen)
    assert result == "FAIL"
    assert named in note
    assert seen == set()


def test_a_nonce_of_exactly_the_length_cap_is_recorded() -> None:
    seen: set[str] = set()
    nonce = "n" * MAX_NONCE_LENGTH
    result, _note = check_nonce({"nonce": nonce, "issuer_id": "iss"}, seen)
    assert result == "PASS"
    assert f"iss\x00{nonce}" in seen


def test_a_full_nonce_index_refuses_new_pairs_and_keeps_every_entry() -> None:
    def receipt(nonce: str, **claims: str) -> dict:
        return {"nonce": nonce, "issuer_id": "iss", **claims}

    seen: set[str] = set()
    # Each recorded receipt takes two entries
    for i in range(MAX_NONCE_INDEX_ENTRIES // 2):
        assert check_nonce(receipt(f"n{i}"), seen)[0] == "PASS"
    full = set(seen)
    assert len(full) == MAX_NONCE_INDEX_ENTRIES
    result, note = check_nonce(receipt("fresh"), seen)
    assert result == "FAIL"
    assert "index full, replay not checkable" in note
    assert seen == full
    assert check_nonce(receipt("n0", action_ref="other"), seen)[0] == "FAIL"
    assert check_nonce(receipt("n0"), seen)[0] == "PASS"
