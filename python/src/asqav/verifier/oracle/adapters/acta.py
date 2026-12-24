"""ACTA: Ed25519, JCS(payload); disjoint from Asqav-native by hex sig, anchors.
JWKS injected, never a live fetch; no pre-hash; ES256/Commitment unchecked."""
# ``chain`` sits in the signed unit, so any change breaks verification.
from __future__ import annotations

from typing import Any

from asqav.verifier import verify_receipt as _vr

from ..adapter import ChainStep, FormatAdapter, SignatureMaterial, key_material
from ..canonical import jcs
from ..core import sha256_hex


    # Decode hex; b'' on malformed input so verify FAILs, never crashes.
def _safe_hex(value: Any) -> bytes:
    if not isinstance(value, str):
        return b""
    try:
        return bytes.fromhex(value)
    except ValueError:
        return b""


def _is_lower_hex(s: Any) -> bool:
    """True for an ACTA signature: non-empty, even-length lowercase hex.
    POSITIVE test only: base64 has uppercase or ``+``/``=``, not hex."""
    return (
        isinstance(s, str)
        and len(s) > 0
        and len(s) % 2 == 0
        and all(c in "0123456789abcdef" for c in s)
    )


    # ACTA signed receipt - Ed25519 over JCS(payload), hex sig, chain incl sig.
class ActaAdapter(FormatAdapter):

    name = "acta"

    def detect(self, doc: dict) -> bool:
        payload = doc.get("payload")
        sig = doc.get("signature")
        if not isinstance(payload, dict) or not isinstance(sig, dict):
            return False
        if "anchors" in doc:  # Asqav-native envelope marker; never ACTA.
            return False
        return _is_lower_hex(sig.get("sig"))

    def extract_signature(self, doc: dict) -> SignatureMaterial:
        sig = doc.get("signature", {})
        return SignatureMaterial(
            sig=_safe_hex(sig.get("sig", "")),
            alg=sig.get("alg", "EdDSA"),
            kid=sig.get("kid", ""),
        )

    def resolve_key(self, doc: dict, key_provider: Any) -> tuple[bytes | None, str]:
        kid = doc.get("signature", {}).get("kid", "")
        keys = key_material(key_provider, "keys")
        for jwk in keys if isinstance(keys, list) else []:
            if not isinstance(jwk, dict) or jwk.get("kid") != kid:
                continue
            if jwk.get("kty") != "OKP" or jwk.get("crv") != "Ed25519":
                return None, f"kid {kid!r} is not an OKP/Ed25519 JWK"
            raw = _vr.key_bytes(jwk.get("x"))
            if len(raw) != 32:
                return None, f"kid {kid!r} Ed25519 key is {len(raw)} bytes, expected 32"
            return raw, f"resolved kid {kid} from ACTA JWK Set"
        return None, f"kid {kid!r} not in ACTA JWK Set"

    def unsigned_members(self, doc: dict) -> list[str]:
        checked = ("alg", "kid", "sig")
        top = [k for k in doc if k not in ("payload", "signature")]
        return top + [f"signature.{k}" for k in doc["signature"] if k not in checked]

    def signing_input(self, doc: dict) -> bytes:
        # Baseline: Ed25519 signs the payload's JCS bytes directly, no pre-hash.
        return jcs(doc.get("payload", {}))

    def chain_step(self, doc: dict) -> ChainStep:
        payload = doc.get("payload", {})
        prev = payload.get("previousReceiptHash")
        is_genesis = "previousReceiptHash" not in payload
        # Full predecessor, signed; bare hex or "sha256:" (ACTA -03 §6.7)
        # selects the form; unknown prefix fails; genesis omits it; null is bad.
        return ChainStep(
            prev_field=prev,
            is_genesis=is_genesis,
            recompute=lambda pred: (
                "sha256:" + sha256_hex(jcs(pred))
                if isinstance(prev, str) and prev.startswith("sha256:")
                else sha256_hex(jcs(pred))
            ),
        )

    def schema(self, doc: dict) -> tuple[str, str]:
        payload = doc.get("payload")
        sig = doc.get("signature")
        if not isinstance(payload, dict) or not isinstance(sig, dict):
            return "FAIL", "ACTA receipt needs object payload and signature"
        missing = [f for f in ("issued_at",) if f not in payload]
        missing += [f"signature.{f}" for f in ("alg", "kid", "sig") if f not in sig]
        # Rev-02 asqav profile: with `type`, `issuer_id` is required too.
        # Upstream A2A receipts carry neither and stay relaxed (not rev-02).
        if "type" in payload:
            if not isinstance(payload["type"], str) or not payload["type"]:
                return "FAIL", "type must be a non-empty namespaced string"
            missing += [f for f in ("issuer_id",) if f not in payload]
        if missing:
            return "FAIL", f"missing required fields: {','.join(missing)}"
        if "previousReceiptHash" in payload and payload["previousReceiptHash"] is None:
            return "FAIL", "genesis must omit previousReceiptHash, not set it null"
        # False-attestation guard: issuer_id must match the signing kid.
        if "issuer_id" in payload and payload["issuer_id"] != sig.get("kid"):
            return "FAIL", "issuer_id must match signature.kid"
        # Bind alg to the EdDSA baseline; reject registry algs not checked here.
        if sig.get("alg") not in ("EdDSA", "Ed25519"):
            return "FAIL", f"unsupported ACTA alg {sig.get('alg')!r}; only EdDSA baseline is implemented"
        return "PASS", "rev-02 required fields present; issuer_id matches kid; EdDSA baseline"
