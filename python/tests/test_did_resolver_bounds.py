"""DID resolver bounds: base58 length cap, canonical base64url JWK only,
and a bare DID resolving to assertionMethod keys alone."""

from __future__ import annotations

import base64

import pytest

from asqav.verifier.oracle.did import b58btc_decode, resolve_ed25519_key

RAW = bytes(range(32))
X = base64.urlsafe_b64encode(RAW).rstrip(b"=").decode("ascii")
DID = "did:web:example.com"


def _jwk_doc(x: str) -> dict:
    vm = {"id": f"{DID}#k", "publicKeyJwk": {"kty": "OKP", "crv": "Ed25519", "x": x}}
    return {"verificationMethod": [vm], "assertionMethod": [f"{DID}#k"]}


def test_b58_decode_caps_input_length() -> None:
    assert b58btc_decode("2" * 256)
    with pytest.raises(ValueError):
        b58btc_decode("2" * 257)


def test_oversized_did_key_is_refused() -> None:
    key, _note = resolve_ed25519_key("did:key:z" + "2" * 5000)
    assert key is None


def test_canonical_jwk_resolves() -> None:
    assert resolve_ed25519_key(f"{DID}#k", {DID: _jwk_doc(X)})[0] == RAW


@pytest.mark.parametrize(
    "x",
    [X + "=", X[:10] + "!" + X[10:], X[:10] + "+" + X[11:], X[:-1] + "9", " " + X],
)
def test_non_canonical_jwk_is_refused(x: str) -> None:
    """Padding, stray or standard-alphabet chars, or nonzero pad bits."""
    assert resolve_ed25519_key(f"{DID}#k", {DID: _jwk_doc(x)})[0] is None


def test_bare_did_ignores_key_agreement_method() -> None:
    vm = {"id": f"{DID}#agree", "publicKeyJwk": {"kty": "OKP", "crv": "Ed25519", "x": X}}
    doc = {"verificationMethod": [vm], "keyAgreement": [f"{DID}#agree"]}
    assert resolve_ed25519_key(DID, {DID: doc})[0] is None


def test_bare_did_resolves_assertion_method() -> None:
    assert resolve_ed25519_key(DID, {DID: _jwk_doc(X)})[0] == RAW
