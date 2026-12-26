"""run_structured reports the nonce axis that run() reports.

Both take a seen_nonces index and report a nonce axis, so one receipt checked
through either documented surface gives the same axis list and a replay signal.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from asqav.verifier.verify_receipt import run_structured
from tests.nonce_testkit import ISSUER, JWKS, OTHER_ACTION, signed_receipt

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


def _nonce_axis(report: dict) -> dict:
    return next(a for a in report["axes"] if a["name"] == "nonce")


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
    def test_a_different_receipt_reusing_the_pair_fails(self, receipt: dict, jwks: dict) -> None:
        """The axis is for a DIFFERENT receipt on the same (issuer, nonce)."""
        seen: set = set()
        first = signed_receipt()
        # NEGCTL: a receipt changed after signing leaves the pair free
        changed = _with_nonce(receipt, first["payload"]["nonce"], ISSUER)
        axis = _nonce_axis(run_structured(changed, jwks, None, seen_nonces=seen))
        assert axis["result"] == "PASS", axis
        replay = signed_receipt(action_ref=OTHER_ACTION)

        assert _nonce_axis(run_structured(first, JWKS, None, seen_nonces=seen))["result"] == "PASS"
        axis = _nonce_axis(run_structured(replay, JWKS, None, seen_nonces=seen))
        assert axis["result"] == "FAIL", axis
        assert axis["failure_class"] == "invalid", axis

    def test_re_verifying_the_identical_receipt_is_not_a_replay(
        self, receipt: dict, jwks: dict
    ) -> None:
        """Checking one receipt twice makes no duplicate-emission finding."""
        seen: set = set()
        # NEGCTL: a receipt changed after signing leaves the pair free
        nonce = signed_receipt()["payload"]["nonce"]
        run_structured(_with_nonce(receipt, nonce, ISSUER), jwks, None, seen_nonces=seen)
        run_structured(signed_receipt(), JWKS, None, seen_nonces=seen)
        axis = _nonce_axis(run_structured(signed_receipt(), JWKS, None, seen_nonces=seen))
        assert axis["result"] == "PASS", axis
        assert "identical receipt" in axis["note"], axis

    def test_a_receipt_with_no_nonce_passes(self, receipt: dict, jwks: dict) -> None:
        """Most receipts declare no nonce; the axis must not punish them."""
        seen: set = set()
        axis = _nonce_axis(run_structured(receipt, jwks, None, seen_nonces=seen))
        assert axis["result"] == "PASS", axis
