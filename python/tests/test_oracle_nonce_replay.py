"""Closed controls_evaluated key set and duplicate-nonce replay flag (435)."""

from __future__ import annotations

from asqav.verifier.oracle.adapters.asqav_native import AsqavNativeAdapter
from tests.nonce_testkit import JWKS, OTHER_ACTION, signed_receipt


def _nonce_results(*receipts: dict) -> list[str]:
    """The nonce results of one adapter that reads the receipts in order."""
    adapter = AsqavNativeAdapter()
    axes = [adapter.extra_axes(doc, JWKS) for doc in receipts]
    return [res for rows in axes for name, res, _note in rows if name == "nonce"]


def test_adapter_flags_duplicate_nonce_across_different_receipts() -> None:
    other = signed_receipt(action_ref=OTHER_ACTION)
    assert _nonce_results(signed_receipt(), other) == ["PASS", "FAIL"]


def test_adapter_reverifying_the_identical_receipt_is_not_a_duplicate() -> None:
    # NEGCTL: the third receipt FAILs, so the first one did claim the nonce
    receipts = (signed_receipt(), signed_receipt(), signed_receipt(action_ref=OTHER_ACTION))
    assert _nonce_results(*receipts) == ["PASS", "PASS", "FAIL"]


def test_adapter_same_nonce_other_issuer_is_not_duplicate() -> None:
    first = signed_receipt()
    second = signed_receipt("foreign", issuer_id="org-2")
    third = signed_receipt("foreign", issuer_id="org-2", action_ref=OTHER_ACTION)
    # NEGCTL: the third receipt FAILs, so the second issuer claimed its own pair
    assert _nonce_results(first, second, third) == ["PASS", "PASS", "FAIL"]


def test_adapter_schema_rejects_unknown_control_key() -> None:
    adapter = AsqavNativeAdapter()
    doc = signed_receipt()
    doc["payload"]["controls_evaluated"] = {"bogus": {}}
    res, note = adapter.schema(doc)
    assert res == "FAIL"
    assert "bogus" in note
