"""Tests for plain-English verify text output and anchor state clarity."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from typer.testing import CliRunner

from asqav import VerificationDetail
from asqav.cli import app
from asqav.client._verify import _anchor_state

runner = CliRunner()


def test_anchor_state_recognizes_confirmed_status_strings() -> None:
    detail = VerificationDetail(
        signer_key_match=True,
        signature_valid=True,
        algorithm_match=True,
        agent_active=True,
        validation_label="valid",
        anchor_status_ots="confirmed",
        anchor_status_rfc3161="confirmed",
    )
    assert _anchor_state(detail) == "confirmed"


def test_anchor_state_accepts_duck_typed_detail_and_handles_none() -> None:
    duck = SimpleNamespace(
        validation_label="verified",
        anchor_status_ots="confirmed",
        anchor_status_rfc3161="confirmed",
    )
    assert _anchor_state(duck) == "confirmed"
    # NEGCTL: missing detail or bare MagicMock must stay unknown
    assert _anchor_state(None) == "unknown"
    assert _anchor_state(MagicMock()) == "unknown"


def test_anchor_state_invalid_overrides_confirmed() -> None:
    # NEGCTL: invalid anchor overrides confirmed on model and duck detail
    detail = VerificationDetail(
        signer_key_match=True,
        signature_valid=True,
        algorithm_match=True,
        agent_active=True,
        validation_label="valid",
        anchor_status_ots="confirmed",
        anchor_status_rfc3161="invalid",
    )
    duck = SimpleNamespace(
        validation_label="valid",
        anchor_status_ots="confirmed",
        anchor_status_rfc3161="invalid",
    )
    assert _anchor_state(detail) == "invalid"
    assert _anchor_state(duck) == "invalid"


@patch("asqav.verify_signature")
def test_verify_text_valid_receipt_has_verdict_confirmed_anchor_and_unique_labels(
    mock_verify: MagicMock,
) -> None:
    mock_verify.return_value = MagicMock(
        verified=True,
        agent_name="demo-agent",
        agent_id="agt_01",
        action_type="payment.wire_transfer",
        algorithm="ML-DSA-65",
        verification_detail=VerificationDetail(
            signer_key_match=True,
            signature_valid=True,
            algorithm_match=True,
            agent_active=True,
            validation_label="valid",
            signed_at_skew_seconds=0,
            chain_valid=True,
            anchor_status_ots="confirmed",
            anchor_status_rfc3161="confirmed",
            anchor_independent_rfc3161="valid",
        ),
    )
    result = runner.invoke(app, ["verify", "sig_ok"])
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[0].startswith("Verdict: VERIFIED - ")
    assert "Anchor: confirmed (external timestamp verified)" in result.output
    assert "Anchor: not reported" not in result.output
    assert "Signing algorithm: ML-DSA-65 (post-quantum signature)" in result.output
    assert "Algorithm: matches" in result.output
    assert sum(1 for ln in lines if ln.startswith("Algorithm:")) == 1
    assert "Clock difference / signed_at skew: 0s" in result.output


@patch("asqav.verify_signature")
def test_verify_text_invalid_receipt_suppresses_pending_timestamps(
    mock_verify: MagicMock,
) -> None:
    # NEGCTL: rejected receipts must not reassure with pending anchor lines
    mock_verify.return_value = MagicMock(
        verified=False,
        agent_name="demo-agent",
        agent_id="agt_02",
        action_type="payment.wire_transfer",
        algorithm="ML-DSA-65",
        verification_detail=VerificationDetail(
            signer_key_match=False,
            signature_valid=False,
            algorithm_match=True,
            agent_active=True,
            validation_label="signature_invalid",
            signed_at_skew_seconds=0,
            chain_valid=False,
            anchor_status_ots="pending",
            anchor_status_rfc3161="pending",
            anchor_independent_rfc3161=None,
        ),
    )
    result = runner.invoke(app, ["verify", "sig_bad"])
    assert result.exit_code == 1, result.output
    lines = result.output.splitlines()
    assert lines[0].startswith("Verdict: REJECTED - ")
    assert "Anchor: skipped (signature is invalid)" in result.output
    assert "OpenTimestamps (Bitcoin): pending" not in result.output
    assert "RFC 3161 timestamp" not in result.output
    assert "normal for a fresh receipt" not in result.output


@patch("asqav.verify_signature")
def test_verify_text_invalid_receipt_still_surfaces_invalid_anchor(
    mock_verify: MagicMock,
) -> None:
    mock_verify.return_value = MagicMock(
        verified=False,
        agent_name="demo-agent",
        agent_id="agt_03",
        action_type="api:call",
        algorithm="ML-DSA-65",
        verification_detail=VerificationDetail(
            signer_key_match=True,
            signature_valid=True,
            algorithm_match=True,
            agent_active=True,
            validation_label="anchor_invalid",
            anchor_status_ots="valid",
            anchor_status_rfc3161="invalid",
            anchor_independent_rfc3161="invalid",
        ),
    )
    result = runner.invoke(app, ["verify", "sig_bad_anchor"])
    assert result.exit_code == 1, result.output
    assert "Verdict: REJECTED - " in result.output
    assert "Anchor: invalid" in result.output
    assert "RFC 3161 timestamp (TSA, independence failed): invalid" in result.output
