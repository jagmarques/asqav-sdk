"""Closed controls_evaluated key set and duplicate-nonce replay flag (435)."""

from __future__ import annotations

from asqav.verifier.oracle.adapters.asqav_native import AsqavNativeAdapter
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


def test_oversized_nonce_is_refused_out_of_the_index() -> None:
    from asqav.verifier.verify_receipt import MAX_NONCE_LENGTH, check_nonce

    seen: set[str] = set()
    result, _note = check_nonce(
        {"nonce": "n" * (MAX_NONCE_LENGTH + 1), "issuer_id": "iss"}, seen
    )
    assert result == "FAIL"
    assert seen == set()


def test_nonce_index_stays_bounded_under_fresh_nonces() -> None:
    from asqav.verifier.verify_receipt import MAX_NONCE_INDEX_ENTRIES, check_nonce

    seen = set()
    for i in range(MAX_NONCE_INDEX_ENTRIES + 50):
        result, _note = check_nonce({"nonce": f"n{i}", "issuer_id": "iss"}, seen)
        assert result == "PASS"
    assert len(seen) <= MAX_NONCE_INDEX_ENTRIES
