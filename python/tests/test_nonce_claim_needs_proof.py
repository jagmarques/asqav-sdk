"""Only a receipt proven to come from its issuer may claim a nonce."""

from __future__ import annotations

import contextlib
import io

import pytest

from asqav.verifier.oracle.adapters.asqav_native import AsqavNativeAdapter
from asqav.verifier.verify_receipt import run, run_structured
from tests.nonce_testkit import JWKS, OTHER_ACTION, UNPROVEN, signed_receipt


def _printed(doc: dict, seen: set) -> tuple[str, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        run(doc, JWKS, None, seen_nonces=seen)
    line = next(text for text in out.getvalue().splitlines() if "] nonce " in text)
    return ("FAIL" if "[FAIL]" in line else "PASS"), line


def _structured(doc: dict, seen: set) -> tuple[str, str]:
    axes = run_structured(doc, JWKS, None, seen_nonces=seen)["axes"]
    return next((a["result"], a["note"]) for a in axes if a["name"] == "nonce")


def _native(doc: dict, seen: set) -> tuple[str, str]:
    adapter = AsqavNativeAdapter()
    adapter._seen_nonces = seen
    axes = adapter.extra_axes(doc, JWKS)
    return next((res, note) for name, res, note in axes if name == "nonce")


every_surface = pytest.mark.parametrize(
    "surface", [_printed, _structured, _native], ids=["run", "run_structured", "native"]
)


@every_surface
@pytest.mark.parametrize("case", UNPROVEN)
def test_an_unproven_receipt_leaves_the_nonce_free(surface, case: str) -> None:
    """The genuine receipt that comes later is not called a replay."""
    seen: set = set()
    result, note = surface(UNPROVEN[case], seen)
    assert (result, "not recorded" in note) == ("PASS", True), note
    assert surface(signed_receipt(), seen)[0] == "PASS"
    # NEGCTL: the genuine receipt did claim it, so a second use is a replay
    assert surface(signed_receipt(action_ref=OTHER_ACTION), seen)[0] == "FAIL"


@every_surface
def test_negctl_an_unproven_receipt_is_still_compared(surface) -> None:
    """NEGCTL: a receipt that may not claim the nonce can be a replay."""
    seen: set = set()
    assert surface(signed_receipt(), seen)[0] == "PASS"
    assert surface(UNPROVEN["revoked_key"], seen)[0] == "FAIL"


def test_run_exit_codes_after_an_altered_receipt() -> None:
    """1 (invalid) for the altered one, 2 (no anchor) for the genuine one."""
    seen: set = set()
    receipts = (UNPROVEN["altered"], signed_receipt())
    codes = [run(doc, JWKS, None, seen_nonces=seen) for doc in receipts]
    assert codes == [1, 2]
