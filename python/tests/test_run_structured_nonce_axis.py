"""run_structured reports the nonce axis that run() reports.

Both take a seen_nonces index and report a nonce axis, so one receipt checked
through either documented surface gives the same axis list and a replay signal.
"""

from __future__ import annotations

import base64
import copy
import json
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from asqav.verifier.verify_receipt import canonical_json, run, run_structured

_VECTOR = (
    Path(__file__).parent.parent.parent
    / "verifier"
    / "conformance-vectors"
    / "asqav-01-genesis-permit"
)


@pytest.fixture
def receipt() -> dict:
    return json.loads((_VECTOR / "receipt.json").read_text())


@pytest.fixture
def jwks() -> dict:
    return json.loads((_VECTOR / "jwks.json").read_text())


_SK = Ed25519PrivateKey.generate()


@pytest.fixture
def signing_jwks(jwks: dict) -> dict:
    out = copy.deepcopy(jwks)
    raw = _SK.public_key().public_bytes_raw()
    out["keys"][0]["public_key"] = base64.b64encode(raw).decode()
    out["keys"][0]["issuer_id"] = "iss-1"
    return out


def _signed(doc: dict) -> dict:
    sig = _SK.sign(canonical_json(doc["payload"]))
    doc["signature"]["sig"] = base64.b64encode(sig).decode()
    return doc


def _axis(report: dict, name: str) -> dict:
    return next(a for a in report["axes"] if a["name"] == name)


def _nonce_axis(report: dict) -> dict:
    return _axis(report, "nonce")


def _with_nonce(receipt: dict, nonce: str, issuer: str = "iss-1") -> dict:
    doc = copy.deepcopy(receipt)
    doc["payload"]["nonce"] = nonce
    doc["payload"]["issuer_id"] = issuer
    return doc


class TestTheNonceAxisIsReported:
    def test_the_axis_is_present_at_all(self, receipt: dict, jwks: dict) -> None:
        """The structured surface reports a nonce axis."""
        names = [a["name"] for a in run_structured(receipt, jwks, None)["axes"]]
        assert "nonce" in names, names

    def test_it_sits_where_run_puts_it(self, receipt: dict, jwks: dict) -> None:
        """nonce follows structure in run(); both surfaces share the order."""
        names = [a["name"] for a in run_structured(receipt, jwks, None)["axes"]]
        assert names[:2] == ["structure", "nonce"], names

    def test_without_an_index_it_says_so(self, receipt: dict, jwks: dict) -> None:
        """No seen-nonce index passes through; the axis is never dropped."""
        axis = _nonce_axis(run_structured(_with_nonce(receipt, "n-1"), jwks, None))
        assert axis["result"] == "PASS"
        assert "no seen-nonce index" in axis["note"]


class TestReplayIsActuallyDetected:
    def test_a_different_receipt_reusing_the_pair_fails(
        self, receipt: dict, signing_jwks: dict
    ) -> None:
        """The axis is for a DIFFERENT receipt on the same (issuer, nonce)."""
        seen: set = set()
        first = _signed(_with_nonce(receipt, "n-1"))
        replay = copy.deepcopy(first)
        replay["payload"]["action_id"] = "act_DIFFERENT"
        _signed(replay)

        report = run_structured(first, signing_jwks, None, seen_nonces=seen)
        assert _axis(report, "signature")["result"] == "PASS", report["axes"]
        assert _nonce_axis(report)["result"] == "PASS"
        axis = _nonce_axis(run_structured(replay, signing_jwks, None, seen_nonces=seen))
        assert axis["result"] == "FAIL", axis
        assert axis["failure_class"] == "invalid", axis

    def test_re_verifying_the_identical_receipt_is_not_a_replay(
        self, receipt: dict, jwks: dict
    ) -> None:
        """Checking one receipt twice makes no duplicate-emission finding."""
        seen: set = set()
        doc = _with_nonce(receipt, "n-2")
        run_structured(doc, jwks, None, seen_nonces=seen)
        axis = _nonce_axis(run_structured(copy.deepcopy(doc), jwks, None, seen_nonces=seen))
        assert axis["result"] == "PASS", axis

    def test_a_receipt_with_no_nonce_passes(self, receipt: dict, jwks: dict) -> None:
        """Most receipts declare no nonce; the axis must not punish them."""
        seen: set = set()
        axis = _nonce_axis(run_structured(receipt, jwks, None, seen_nonces=seen))
        assert axis["result"] == "PASS", axis


class TestOnlySignedReceiptsClaimANonce:
    def _pair(self, receipt: dict) -> tuple[dict, dict]:
        genuine = _signed(_with_nonce(receipt, "n-3"))
        forged = copy.deepcopy(genuine)
        forged["payload"]["action_id"] = "act_FORGED"
        return forged, genuine

    def test_structured_failure_leaves_the_index_untouched(
        self, receipt: dict, signing_jwks: dict
    ) -> None:
        """A forged receipt on the pair cannot make the genuine one a replay."""
        seen: set = set()
        forged, genuine = self._pair(receipt)
        report = run_structured(forged, signing_jwks, None, seen_nonces=seen)
        assert _axis(report, "signature")["result"] == "FAIL", report["axes"]
        assert seen == set()
        report = run_structured(genuine, signing_jwks, None, seen_nonces=seen)
        assert _axis(report, "signature")["result"] == "PASS", report["axes"]
        assert _nonce_axis(report)["result"] == "PASS", report["axes"]
        assert len(seen) == 2

    def test_run_failure_leaves_the_index_untouched(
        self, receipt: dict, signing_jwks: dict, capsys: pytest.CaptureFixture
    ) -> None:
        """run() keeps the same boundary as run_structured()."""
        seen: set = set()
        forged, genuine = self._pair(receipt)
        assert run(forged, signing_jwks, None, seen_nonces=seen) == 1
        assert seen == set()
        run(genuine, signing_jwks, None, seen_nonces=seen)
        assert len(seen) == 2
        assert "duplicate nonce" not in capsys.readouterr().out
