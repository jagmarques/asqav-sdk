"""Shared DID resolver: verificationMethod DID URL to a raw Ed25519 key.
did:key resolves inline; any other method reads the caller's map. No network."""
from __future__ import annotations

import base64
import re

#: Bitcoin base58 alphabet - the base58btc encoding multibase 'z' uses.
_B58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_B58_INDEX = {ch: i for i, ch in enumerate(_B58_ALPHABET)}

#: Longest base58btc text decoded. An Ed25519 multikey is 48 chars; the cap
#: bounds the quadratic big-int decode an oversized DID would trigger.
_B58_MAX_CHARS = 256

#: Unpadded base64url, the only JWK coordinate form accepted.
_B64URL = re.compile(r"[A-Za-z0-9_-]+")

#: Multicodec prefix for an Ed25519 public key (unsigned-varint 0xed01).
_ED25519_MULTICODEC = b"\xed\x01"


    # Base58 is encoding, not crypto: the decoder keeps leading-zero bytes as
    # '1's, pinned by a unit test against the upstream did:key vectors.
def b58btc_decode(text: str) -> bytes:
    if len(text) > _B58_MAX_CHARS:
        raise ValueError(f"base58btc text longer than {_B58_MAX_CHARS} chars")
    num = 0
    for ch in text:
        if ch not in _B58_INDEX:
            raise ValueError(f"invalid base58btc character: {ch!r}")
        num = num * 58 + _B58_INDEX[ch]
    body = num.to_bytes((num.bit_length() + 7) // 8, "big") if num else b""
    pad = len(text) - len(text.lstrip("1"))
    return b"\x00" * pad + body


    # Return the raw 32-byte Ed25519 key from a ``did:key`` 'z...' identifier.
def _decode_did_key(identifier: str) -> bytes | None:
    if not identifier.startswith("z"):
        return None  # only multibase base58btc did:key is decoded here
    try:
        decoded = b58btc_decode(identifier[1:])
    except ValueError:
        return None
    if not decoded.startswith(_ED25519_MULTICODEC):
        return None  # not an Ed25519 did:key (e.g. a different curve)
    key = decoded[len(_ED25519_MULTICODEC) :]
    return key if len(key) == 32 else None


    # Coerce injected key material (raw bytes or hex) to raw 32-byte form.
def _coerce_raw(material: object) -> bytes | None:
    if isinstance(material, bytes):
        raw = material
    elif isinstance(material, str):
        try:
            raw = bytes.fromhex(material)
        except ValueError:
            return None
    else:
        return None
    return raw if len(raw) == 32 else None


    # OKP/Ed25519 JWK -> raw 32-byte key; None for other curves or bad bytes.
def _raw_from_jwk(jwk: object) -> bytes | None:
    if not isinstance(jwk, dict) or jwk.get("kty") != "OKP" or jwk.get("crv") != "Ed25519":
        return None
    x = jwk.get("x")
    if not isinstance(x, str):
        return None
    if not _B64URL.fullmatch(x):
        return None
    try:
        raw = base64.urlsafe_b64decode(x + "=" * (-len(x) % 4))
    except (ValueError, base64.binascii.Error):
        return None
    # Canonical form only: nonzero pad bits let two strings share one key.
    if base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii") != x:
        return None
    return raw if len(raw) == 32 else None


    # Extract the raw Ed25519 key one DID-document verificationMethod publishes.
def _raw_from_verification_method(vm: object) -> bytes | None:
    if not isinstance(vm, dict):
        return None
    multibase = vm.get("publicKeyMultibase")
    if isinstance(multibase, str):
        # A Multikey multibase value is shaped exactly like a did:key id.
        key = _decode_did_key(multibase)
        if key is not None:
            return key
    jwk = _raw_from_jwk(vm.get("publicKeyJwk"))
    if jwk is not None:
        return jwk
    b58 = vm.get("publicKeyBase58")
    if isinstance(b58, str):
        try:
            raw = b58btc_decode(b58)
        except ValueError:
            return None
        return raw if len(raw) == 32 else None
    return None


    # Walk an injected DID document: exact fragment match, else (bare DID) only
    # assertionMethod-authorized methods; keyAgreement keys never sign.
def _key_from_did_document(did_doc: dict, did_url: str) -> tuple[bytes | None, str]:
    methods = did_doc.get("verificationMethod")
    methods = [vm for vm in methods if isinstance(vm, dict)] if isinstance(methods, list) else []
    assertion = did_doc.get("assertionMethod")
    assertion = assertion if isinstance(assertion, list) else []
    pool = methods + [vm for vm in assertion if isinstance(vm, dict)]
    if "#" in did_url:
        pool = [vm for vm in pool if vm.get("id") == did_url]
        if not pool:
            return None, f"no verificationMethod {did_url!r} in injected DID document"
    else:
        refs = {vm for vm in assertion if isinstance(vm, str)}
        pool = [vm for vm in methods if vm.get("id") in refs]
        pool += [vm for vm in assertion if isinstance(vm, dict)]
    for vm in pool:
        key = _raw_from_verification_method(vm)
        if key is not None:
            return key, f"resolved {vm.get('id', did_url)} from injected DID document"
    return None, f"no Ed25519 verificationMethod for {did_url!r} in injected DID document"


def resolve_ed25519_key(
    did_url: str, injected: dict | None = None
) -> tuple[bytes | None, str]:
    """Resolve a verificationMethod DID URL to ``(raw_key_or_None, note)``.
    Full DID first, then the bare DID; an unmapped DID is None (fail closed)."""
    if not isinstance(did_url, str) or not did_url.startswith("did:"):
        return None, f"not a DID URL: {did_url!r}"
    bare = did_url.split("#", 1)[0]
    if bare.startswith("did:key:"):
        key = _decode_did_key(bare[len("did:key:") :])
        if key is None:
            return None, "did:key identifier is not a base58btc Ed25519 multikey"
        return key, "resolved did:key inline (multicodec ed25519)"
    keys = injected if isinstance(injected, dict) else {}
    for candidate in (did_url, bare):
        if candidate in keys:
            material = keys[candidate]
            if isinstance(material, dict):
                return _key_from_did_document(material, did_url)
            raw = _coerce_raw(material)
            if raw is None:
                return None, f"injected key for {candidate!r} is not a 32-byte Ed25519 key"
            return raw, f"resolved {candidate} from injected map"
    return None, f"no injected key for {did_url!r} (oracle never fetches a DID document)"
