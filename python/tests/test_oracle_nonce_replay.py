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
    from asqav.verifier.verify_receipt import check_nonce

    # Independent boundary fixture (do not import MAX_NONCE_LENGTH so base fails
    # the refusal assertion instead of ImportError).
    seen: set[str] = set()
    ok_res, _ = check_nonce({"nonce": "n" * 256, "issuer_id": "iss"}, seen)
    assert ok_res == "PASS"
    before = set(seen)
    for bad in (
        {"nonce": "n" * 257, "issuer_id": "iss"},
        {"nonce": "ok", "issuer_id": "i" * 257},
        {"nonce": 123, "issuer_id": "iss"},
        {"nonce": "ok", "issuer_id": None},
    ):
        result, _note = check_nonce(bad, seen)
        assert result == "FAIL", bad
        assert seen == before


def test_nonce_index_stays_bounded_and_evicts_whole_records() -> None:
    import hashlib
    import json

    from asqav.verifier.verify_receipt import check_nonce

    def pair_marker(issuer: str, nonce: str) -> str:
        digest = hashlib.sha256(
            json.dumps([issuer, nonce], separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        return f"p:{digest}"

    seen: set[str] = set()
    total = 10_050
    for i in range(total):
        result, _note = check_nonce({"nonce": f"n{i}", "issuer_id": "iss"}, seen)
        assert result == "PASS"
    assert 0 < len(seen) <= 10_000
    assert len(seen) % 2 == 0

    retained = [i for i in range(total) if pair_marker("iss", f"n{i}") in seen]
    assert len(retained) == len(seen) // 2
    assert retained
    for i in retained:
        same = check_nonce({"nonce": f"n{i}", "issuer_id": "iss"}, seen)
        assert same[0] == "PASS", (i, same)
        changed = check_nonce(
            {"nonce": f"n{i}", "issuer_id": "iss", "action_ref": OTHER_ACTION}, seen
        )
        assert changed[0] == "FAIL", (i, changed)
