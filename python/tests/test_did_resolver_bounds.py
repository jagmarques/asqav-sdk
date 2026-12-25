"""DID resolver bounds: base58 length cap, canonical base64url JWK only,
and a DID resolving to assertionMethod keys alone, with or without a fragment."""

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

@pytest.mark.parametrize("purpose", ["keyAgreement", "authentication"])
def test_negctl_fragment_resolves_only_under_assertion_method(purpose: str) -> None:
    # NEGCTL: the planted bad input must be refused by the code the other tests use
    vm = {"id": f"{DID}#other", "publicKeyJwk": {"kty": "OKP", "crv": "Ed25519", "x": X}}
    doc = {"verificationMethod": [vm], purpose: [vm["id"]], "assertionMethod": [f"{DID}#k"]}
    key, note = resolve_ed25519_key(vm["id"], {DID: doc})
    assert key is None and "no verificationMethod" in note
    doc["assertionMethod"] = [vm["id"]]
    assert resolve_ed25519_key(vm["id"], {DID: doc})[0] == RAW


def test_fragment_resolves_a_method_embedded_in_assertion_method() -> None:
    vm = {"id": f"{DID}#k", "publicKeyJwk": {"kty": "OKP", "crv": "Ed25519", "x": X}}
    assert resolve_ed25519_key(f"{DID}#k", {DID: {"assertionMethod": [vm]}})[0] == RAW


@pytest.mark.parametrize("did_url", [DID, f"{DID}#k"])
def test_method_id_that_is_no_text_is_skipped(did_url: str) -> None:
    doc = _jwk_doc(X)
    doc["verificationMethod"].insert(0, {"id": [f"{DID}#k"]})
    assert resolve_ed25519_key(did_url, {DID: doc})[0] == RAW
