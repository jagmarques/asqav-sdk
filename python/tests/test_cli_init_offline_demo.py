"""Tests for `asqav init --demo` / `--local` offline cryptographic demo."""

from __future__ import annotations

import base64
import json
import os
import sys
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from typer.testing import CliRunner  # noqa: E402

from asqav import cli as asqav_cli  # noqa: E402
from asqav import credentials as creds  # noqa: E402
from asqav.cli import app  # noqa: E402

runner = CliRunner()


def test_NEGCTL_offline_home_excludes_inherited_configuration(request, tmp_path, monkeypatch):
    from . import conftest

    monkeypatch.setenv("ASQAV_API_URL", "https://example.invalid")
    assert hasattr(conftest, "home"), "offline commands need the shared isolated home"
    home = request.getfixturevalue("home")
    assert home == tmp_path
    assert os.environ["HOME"] == str(tmp_path)
    for name in ("ASQAV_CREDENTIALS_PATH", "ASQAV_API_KEY", "ASQAV_API_BASE", "ASQAV_API_URL"):
        assert name not in os.environ


def test_init_demo_offline_succeeds_without_api_key(home, monkeypatch) -> None:
    monkeypatch.chdir(home)
    result = runner.invoke(app, ["init", "--demo"])
    assert result.exit_code == 0, result.output
    assert "Detected framework: python" in result.output
    assert "Offline cryptographic demo" in result.output
    assert "PASS" in result.output
    assert "ed25519" in result.output
    assert "sha256:" in result.output
    assert "asqav login" in result.output
    assert "asqav audit-pack" in result.output


def test_init_local_forces_offline_even_with_api_key(home, monkeypatch) -> None:
    monkeypatch.chdir(home)
    monkeypatch.setenv("ASQAV_API_KEY", "sk_live_unused")
    result = runner.invoke(app, ["init", "--local"])
    assert result.exit_code == 0, result.output
    assert "Offline cryptographic demo" in result.output
    assert "PASS" in result.output


def test_init_demo_json_schema_without_api_key(home, monkeypatch) -> None:
    monkeypatch.chdir(home)
    result = runner.invoke(app, ["init", "--demo", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["mode"] == "offline"
    assert payload["framework"] == "python"
    assert payload["written_file"] is None

    demo = payload["demo"]
    assert demo["algorithm"] == "ed25519"
    assert demo["verdict"] == "PASS"
    assert demo["verified"] is True
    assert demo["digest"].startswith("sha256:")
    assert demo["receipt_id"].startswith("rcpt_demo_")
    assert demo["public_key_fingerprint"].startswith("sha256:")
    assert "BEGIN PUBLIC KEY" in demo["public_key_pem"]
    assert demo["receipt"]["action_type"] == "asqav:init-demo"
    assert "asqav login" in payload["next_steps"]

    assert hasattr(asqav_cli, "_verify_offline_init_demo")
    assert asqav_cli._verify_offline_init_demo(
        demo["receipt"],
        demo["signature"],
        demo["public_key_pem"].encode("ascii"),
    )


def test_offline_demo_rejects_tamper_and_bad_signature() -> None:
    assert hasattr(asqav_cli, "_run_offline_init_demo")
    assert hasattr(asqav_cli, "_verify_offline_init_demo")
    demo = asqav_cli._run_offline_init_demo("python")
    pub_pem = demo["public_key_pem"].encode("ascii")
    assert asqav_cli._verify_offline_init_demo(demo["receipt"], demo["signature"], pub_pem) is True

    tampered = dict(demo["receipt"])
    tampered["action_type"] = "asqav:tampered"
    assert asqav_cli._verify_offline_init_demo(tampered, demo["signature"], pub_pem) is False

    raw_sig = bytearray(base64.b64decode(demo["signature"]))
    raw_sig[0] ^= 0xFF
    bad_sig = base64.b64encode(bytes(raw_sig)).decode("ascii")
    assert asqav_cli._verify_offline_init_demo(demo["receipt"], bad_sig, pub_pem) is False

    other = asqav_cli._run_offline_init_demo("python")
    assert (
        asqav_cli._verify_offline_init_demo(
            demo["receipt"], demo["signature"], other["public_key_pem"].encode("ascii")
        )
        is False
    )


@patch("asqav.govern")
def test_init_demo_with_api_key_keeps_cloud_path(
    mock_govern: MagicMock, home, monkeypatch
) -> None:
    monkeypatch.chdir(home)
    monkeypatch.setenv("ASQAV_API_KEY", "sk_test_cloud")
    mock_govern.return_value.sign.return_value = MagicMock(signature_id="sig_cloud_1")

    result = runner.invoke(app, ["init", "--demo", "--write", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["mode"] == "cloud"
    assert payload["written_file"] == "asqav_governance.py"
    assert payload["demo"]["signature_id"] == "sig_cloud_1"
    assert (home / "asqav_governance.py").exists()
    mock_govern.assert_called_once_with(
        api_key="sk_test_cloud", base_url=creds.resolve_api_base(), agent_name="asqav-init-demo"
    )
