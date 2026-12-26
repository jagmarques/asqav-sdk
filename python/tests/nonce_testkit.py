"""Signed receipts over one issuer nonce, and ones that prove no issuer."""

from __future__ import annotations

import base64

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from asqav.verifier.verify_receipt import canonical_json

ISSUER = "org-1"
OTHER_ACTION = "sha256:" + "9" * 64
_KEYS = {kid: Ed25519PrivateKey.generate() for kid in ("own", "foreign", "leaked", "revoked")}


def _published(kid: str, issuer: str = ISSUER, status: str = "active", **extra: str) -> dict:
    raw = _KEYS[kid].public_key().public_bytes_raw()
    return {
        "kid": kid, "issuer_id": issuer, "alg": "Ed25519", "status": status,
        "public_key": base64.b64encode(raw).decode(), **extra,
    }


JWKS = {
    "keys": [
        _published("own"),
        _published("foreign", issuer="org-2"),
        _published("leaked", status="compromised"),
        _published("revoked", status="revoked", revoked_at="2026-08-01T00:00:00Z"),
    ]
}


def signed_receipt(kid: str = "own", **claims: object) -> dict:
    """A receipt over the shared nonce, signed by the directory key kid."""
    payload = {
        "type": "protectmcp:decision",
        "v": 1,
        "mode": "payload",
        "issued_at": "2026-06-01T19:26:44Z",
        "issuer_id": ISSUER,
        "agent_id": "agt-1",
        "action_ref": "sha256:" + "8" * 64,
        "payload_digest": {"hash": "8" * 64, "size": 1},
        "policy_digest": "sha256:" + "3" * 64,
        "previousReceiptHash": "0" * 64,
        "decision": "allow",
        "nonce": "ab" * 12,
        **claims,
    }
    sig = base64.b64encode(_KEYS[kid].sign(canonical_json(payload))).decode()
    signature = {"alg": "Ed25519", "kid": kid, "sig": sig}
    return {"payload": payload, "signature": signature, "anchors": []}


def altered_receipt() -> dict:
    """A receipt changed after it was signed, so its signature FAILs."""
    doc = signed_receipt()
    doc["payload"]["action_ref"] = OTHER_ACTION
    return doc


#: NEGCTL inputs: each breaks one gate, which is the signature,
#: issuer_bind, key_status or key_binding.
UNPROVEN = {
    "altered": altered_receipt(),
    "foreign_key": signed_receipt("foreign", action_ref=OTHER_ACTION),
    "leaked_key": signed_receipt("leaked", action_ref=OTHER_ACTION),
    "revoked_key": signed_receipt("revoked", action_ref=OTHER_ACTION),
    "other_thumbprint": signed_receipt(key_thumbprint="sha256:none", action_ref=OTHER_ACTION),
}
