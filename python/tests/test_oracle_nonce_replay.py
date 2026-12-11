"""Closed controls_evaluated key set and duplicate-nonce replay flag (435)."""

from __future__ import annotations

import base64
import copy

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from asqav.verifier.oracle.adapters.asqav_native import AsqavNativeAdapter

_SK = Ed25519PrivateKey.generate()
_JWKS = {
    "keys": [
        {
            "kid": "k",
            "issuer_id": "org-1",
            "alg": "Ed25519",
            "status": "active",
            "public_key": base64.b64encode(_SK.public_key().public_bytes_raw()).decode(),
        }
    ]
}


def _doc(nonce: str) -> dict:
    return {
        "payload": {
            "type": "protectmcp:decision",
            "v": 1,
            "mode": "payload",
            "issued_at": "2026-06-01T19:26:44Z",
            "issuer_id": "org-1",
            "agent_id": "agt-1",
            "action_ref": "sha256:" + "8" * 64,
            "payload_digest": {"hash": "8" * 64, "size": 1},
            "policy_digest": "sha256:" + "3" * 64,
            "previousReceiptHash": "0" * 64,
            "decision": "allow",
            "nonce": nonce,
        },
        "signature": {"alg": "ML-DSA-65", "kid": "k", "sig": "AAAA"},
        "anchors": [],
    }


def _signed(doc: dict) -> dict:
    out = copy.deepcopy(doc)
    msg = AsqavNativeAdapter().signing_input(out)
    out["signature"] = {
        "alg": "Ed25519",
        "kid": "k",
        "sig": base64.b64encode(_SK.sign(msg)).decode(),
    }
    return out


def _axis_results(adapter: AsqavNativeAdapter, doc: dict, jwks: dict | None = None) -> dict:
    axes = adapter.extra_axes(doc, jwks or {"keys": []})
    return {name: res for name, res, _note in axes}


def test_adapter_flags_duplicate_nonce_across_different_receipts() -> None:
    adapter = AsqavNativeAdapter()
    first = _axis_results(adapter, _signed(_doc("ab" * 12)), _JWKS)
    other = _doc("ab" * 12)
    other["payload"]["action_ref"] = "sha256:" + "9" * 64
    second = _axis_results(adapter, _signed(other), _JWKS)
    assert first["nonce"] == "PASS"
    assert second["nonce"] == "FAIL"


def test_adapter_unverified_receipt_does_not_claim_the_nonce() -> None:
    """A forged receipt on the pair cannot make the genuine one a replay."""
    adapter = AsqavNativeAdapter()
    genuine = _signed(_doc("ab" * 12))
    forged = copy.deepcopy(genuine)
    forged["payload"]["action_ref"] = "sha256:" + "9" * 64
    assert _axis_results(adapter, forged, _JWKS)["nonce"] == "PASS"
    assert adapter._seen_nonces == set()
    assert _axis_results(adapter, genuine, _JWKS)["nonce"] == "PASS"
    assert len(adapter._seen_nonces) == 2


def test_adapter_reverifying_the_identical_receipt_is_not_a_duplicate() -> None:
    adapter = AsqavNativeAdapter()
    first = _axis_results(adapter, _doc("ab" * 12))
    second = _axis_results(adapter, _doc("ab" * 12))
    assert first["nonce"] == "PASS"
    assert second["nonce"] == "PASS"


def test_adapter_same_nonce_other_issuer_is_not_duplicate() -> None:
    adapter = AsqavNativeAdapter()
    a = _doc("cd" * 12)
    b = _doc("cd" * 12)
    b["payload"]["issuer_id"] = "org-2"
    assert _axis_results(adapter, a)["nonce"] == "PASS"
    assert _axis_results(adapter, b)["nonce"] == "PASS"


def test_adapter_schema_rejects_unknown_control_key() -> None:
    adapter = AsqavNativeAdapter()
    doc = _doc("ef" * 12)
    doc["payload"]["controls_evaluated"] = {"bogus": {}}
    res, note = adapter.schema(doc)
    assert res == "FAIL"
    assert "bogus" in note
