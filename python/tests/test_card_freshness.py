"""verify_card freshness, nonce binding and signature negative controls."""

from __future__ import annotations

import base64
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from asqav.verifier.verify_card import (
    CARD_EXPIRED,
    CARD_TTL_SECONDS,
    NONCE_MISMATCH,
    NONCE_UNBOUND,
    SIGNATURE_INVALID,
    verify_card,
)
from asqav.verifier.verify_receipt import canonical_json

ML_DSA_65 = pytest.importorskip("dilithium_py.ml_dsa").ML_DSA_65
SIGNED_AT = datetime(2026, 4, 22, 20, 0, tzinfo=timezone.utc)
NONCE = "n" * 32
VECTORS_PATH = Path(__file__).resolve().parents[2] / "conformance" / "vectors.json"
VECTORS = {vector["name"]: vector for vector in json.loads(VECTORS_PATH.read_text(encoding="utf-8"))["vectors"]}


@pytest.fixture(scope="module")
def keypair():
    return ML_DSA_65.keygen()


def _signed_card(keypair, **fields):
    pk, sk = keypair
    card = {
        "agent_id": "agt_demo",
        "algorithm": "ML-DSA-65",
        "agent_public_key": base64.b64encode(pk).decode(),
        "card_signed_at": SIGNED_AT.isoformat(),
        "card_expires_at": (SIGNED_AT + timedelta(seconds=CARD_TTL_SECONDS)).isoformat(),
        "card_version": "a2a.v1",
        "name": "demo-agent",
        "schemaVersion": "1.0",
        "nonce_bound": True,
        "client_nonce": NONCE,
    }
    for name, value in fields.items():
        if value is None:
            card.pop(name, None)
        else:
            card[name] = value
    card["card_signature"] = base64.b64encode(ML_DSA_65.sign(sk, canonical_json(card))).decode()
    return card


def test_signed_fresh_card_passes(keypair):
    card = _signed_card(keypair)
    assert verify_card(card, NONCE, SIGNED_AT + timedelta(seconds=60)) == []


# NEGCTL
def test_expired_card_returns_card_expired(keypair):
    now = SIGNED_AT + timedelta(seconds=60)
    card = _signed_card(keypair, card_expires_at=(now - timedelta(seconds=1)).isoformat())
    assert verify_card(card, NONCE, now) == [CARD_EXPIRED]
    assert verify_card(_signed_card(keypair, card_expires_at="?"), NONCE, now) == [CARD_EXPIRED]
    stale = _signed_card(keypair, card_expires_at=None)
    past_ttl = SIGNED_AT + timedelta(seconds=CARD_TTL_SECONDS + 1)
    assert verify_card(stale, NONCE, past_ttl) == [CARD_EXPIRED]


# NEGCTL
def test_unbound_card_with_expected_nonce_returns_nonce_unbound(keypair):
    now = SIGNED_AT + timedelta(seconds=60)
    unbound = _signed_card(keypair, nonce_bound=False)
    assert verify_card(unbound, NONCE, now) == [NONCE_UNBOUND]
    unmarked = _signed_card(keypair, nonce_bound=False, client_nonce=None)
    assert verify_card(unmarked, "a" * 32, now) == [NONCE_UNBOUND]


def test_mismatched_nonce_returns_nonce_mismatch(keypair):
    card = _signed_card(keypair)
    assert verify_card(card, "b" * 32, SIGNED_AT + timedelta(seconds=60)) == [NONCE_MISMATCH]


def test_tampered_card_returns_signature_invalid(keypair):
    card = _signed_card(keypair)
    card["card_version"] = "a2a.v0"
    assert verify_card(card, NONCE, SIGNED_AT + timedelta(seconds=60)) == [SIGNATURE_INVALID]


# NEGCTL
def test_stale_card_vector_returns_card_expired():
    vector = VECTORS["stale_card"]
    now = datetime(2026, 4, 22, 20, 1, tzinfo=timezone.utc)
    assert verify_card(vector["input"], None, now) == [CARD_EXPIRED, SIGNATURE_INVALID]


# NEGCTL
def test_nonce_mismatch_vector_returns_nonce_mismatch():
    vector = VECTORS["nonce_mismatch"]
    signed_at = datetime.fromisoformat(vector["input"]["card_signed_at"])
    failures = verify_card(vector["input"], vector["peer_sent_nonce"], signed_at + timedelta(seconds=60))
    assert failures == [NONCE_MISMATCH, SIGNATURE_INVALID]
    assert CARD_EXPIRED not in failures


def test_downgrade_vector_returns_signature_invalid():
    vector = VECTORS["card_version_downgrade"]
    signed_at = datetime.fromisoformat(vector["input"]["card_signed_at"])
    assert verify_card(vector["input"], None, signed_at + timedelta(seconds=60)) == [SIGNATURE_INVALID]


def _card_vector_problems(vectors):
    problems = []
    for name, vector in vectors.items():
        if "card_signed_at" not in vector.get("input", {}):
            continue
        canonical = canonical_json(vector["input"])
        if canonical.decode("utf-8") != vector["canonical"]:
            problems.append(f"{name}: canonical")
        if hashlib.sha256(canonical).hexdigest() != vector["sha256"]:
            problems.append(f"{name}: sha256")
    return problems


def test_sdk_card_vectors_match_asqav():
    assert _card_vector_problems(VECTORS) == []


def test_sdk_card_vector_negctl_checks_unlisted_card():
    # NEGCTL: an unlisted card vector with a planted digest must be checked.
    vector = dict(VECTORS["tampered_signature"], sha256="0" * 64)
    vectors = dict(VECTORS, unlisted_card=vector)
    assert _card_vector_problems(vectors) == ["unlisted_card: sha256"]
