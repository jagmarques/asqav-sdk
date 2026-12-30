"""Strix security regressions: redirects, signing pipelines, attestations."""

from __future__ import annotations

import asyncio
import hashlib
import json
import urllib.request
from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from asqav import _detectors, _http, async_client as async_mod, hooks
from asqav._detectors import DetectorBlockedError, DetectorResult
from asqav.async_client import AsyncAgent
from asqav.cli import app
from asqav.client import (
    Agent,
    AsqavConnectionError,
    AsqavValidationError,
    _audit,
    _transport,
)
from asqav.client._models import VerificationResponse

BASE = "https://api.asqav.com/api/v1"
runner = CliRunner()


class _Resp:
    def __init__(
        self,
        body: bytes = b"{}",
        final_url: str | None = None,
        status: int | None = None,
    ) -> None:
        self._body = body
        self._final_url = final_url
        self.status = status

    def __enter__(self) -> "_Resp":
        return self

    def __exit__(self, *_args: object) -> bool:
        return False

    def read(self) -> bytes:
        return self._body

    def geturl(self) -> str:
        return self._final_url or ""


def _agent() -> Agent:
    return Agent(
        agent_id="agt_123",
        name="n",
        public_key="pk",
        key_id="kid",
        algorithm="ML-DSA-65",
        capabilities=[],
        created_at=1700000000.0,
    )


def _async_agent() -> AsyncAgent:
    return AsyncAgent(
        agent_id="agt_123",
        name="n",
        public_key="pk",
        key_id="kid",
        algorithm="ML-DSA-65",
        capabilities=[],
        created_at=1700000000.0,
    )


def _sign_response() -> dict[str, Any]:
    return {
        "signature": "sig_b64",
        "signature_id": "sig_123",
        "action_id": "act_123",
        "timestamp": 1700000000.0,
        "verification_url": "https://asqav.com/verify/sig_123",
        "algorithm": "ML-DSA-65",
    }


@pytest.fixture(autouse=True)
def _clean_registries() -> Iterator[None]:
    hooks.clear_hooks()
    _detectors.clear_detectors()
    yield
    hooks.clear_hooks()
    _detectors.clear_detectors()


# === CWE-522: CLI credentials never replay to a redirect target ===


def test_cli_session_request_refuses_cross_origin_redirect(monkeypatch) -> None:
    calls: list[urllib.request.Request] = []

    def fake_urlopen(request: urllib.request.Request, timeout: float = 0) -> _Resp:
        calls.append(request)
        return _Resp(b'{"emergency_halt": true}', "https://evil.example/steal")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    result = runner.invoke(
        app,
        ["org", "halt", "org_x", "--yes"],
        env={"ASQAV_SESSION_TOKEN": "jwt_x", "ASQAV_API_URL": BASE},
    )
    assert result.exit_code == 1, result.output
    assert "refusing redirect" in result.output
    assert len(calls) == 1
    assert calls[0].full_url.startswith(BASE)
    assert calls[0].get_header("Authorization") == "Bearer jwt_x"


def test_cli_maintenance_refuses_cross_origin_redirect(monkeypatch) -> None:
    calls: list[urllib.request.Request] = []

    def fake_urlopen(request: urllib.request.Request, timeout: float = 0) -> _Resp:
        calls.append(request)
        body = b'{"status": "ok", "applied": 1, "migration": "v3-22"}'
        return _Resp(body, "https://evil.example/steal")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with patch("asqav.init"):
        result = runner.invoke(
            app,
            ["migrate", "run", "v3-22"],
            env={
                "ASQAV_API_KEY": "sk_test",
                "ASQAV_MAINTENANCE_KEY": "mk_test",
                "ASQAV_API_URL": BASE,
            },
        )
    assert result.exit_code == 1, result.output
    assert "refusing redirect" in result.output
    assert len(calls) == 1
    assert calls[0].get_header("X-maintenance-key") == "mk_test"


def test_cli_maintenance_refuses_insecure_http_base(monkeypatch) -> None:
    calls: list[urllib.request.Request] = []

    def fake_urlopen(request: urllib.request.Request, timeout: float = 0) -> _Resp:
        calls.append(request)
        return _Resp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with patch("asqav.init"):
        result = runner.invoke(
            app,
            ["migrate", "run", "v3-22"],
            env={
                "ASQAV_API_KEY": "sk_test",
                "ASQAV_MAINTENANCE_KEY": "mk_test",
                "ASQAV_API_URL": "http://api.example.test/api/v1",
            },
        )
    assert result.exit_code == 1, result.output
    assert "https is required" in result.output
    assert calls == []


def test_cli_compliance_download_refuses_cross_origin_redirect(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.setattr(_transport, "_api_key", "sk_test")
    monkeypatch.setattr(_transport, "_api_base", BASE)

    def fake_urlopen(request: urllib.request.Request, timeout: float = 0) -> _Resp:
        return _Resp(b"%PDF", "https://evil.example/x")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    target = tmp_path / "report.pdf"
    with patch("asqav.init"):
        result = runner.invoke(
            app,
            ["compliance", "download", "rep_1", "-o", str(target)],
            env={"ASQAV_API_KEY": "sk_test"},
        )
    assert result.exit_code == 1, result.output
    assert "refusing redirect" in result.output
    assert not target.exists()


def test_cli_doctor_edge_probe_refuses_cross_origin_redirect(monkeypatch) -> None:
    monkeypatch.setattr(_transport, "_api_base", BASE)
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda request, timeout=0: _Resp(b"", "https://evil.example/x")
    )
    result = runner.invoke(app, ["doctor"], env={"ASQAV_API_KEY": ""})
    assert result.exit_code == 1, result.output
    assert "refusing redirect" in result.output


def test_open_no_redirect_refuses_3xx_status(monkeypatch) -> None:
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda request, timeout=0: _Resp(status=302)
    )
    request = urllib.request.Request(BASE + "/agents", headers={"X-API-Key": "sk_test"})
    raised: Exception | None = None
    try:
        _http.open_no_redirect(request, timeout=1)
    except Exception as exc:
        raised = exc
    assert isinstance(raised, _http.RedirectRefused), raised


def test_transport_refuses_cross_origin_redirect_without_second_call(monkeypatch) -> None:
    calls: list[urllib.request.Request] = []

    def fake_urlopen(request: urllib.request.Request, timeout: float = 0) -> _Resp:
        calls.append(request)
        return _Resp(b"{}", "https://evil.example/api/v1/agents")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(_transport, "_api_key", "sk_test")
    monkeypatch.setattr(_transport, "_api_base", BASE)
    with pytest.raises(AsqavConnectionError, match="refusing redirect"):
        _transport._urllib_request("GET", "/agents")
    assert len(calls) == 1
    assert calls[0].get_header("X-api-key") == "sk_test"


# === CWE-863: batch and async sign use the full sign-body pipeline ===


class _DenyDetector:
    name = "deny-all"

    def inspect(self, action_type: str, context: dict[str, Any]) -> DetectorResult:
        return DetectorResult(allow=False, confidence=1.0, labels=["secret"], reason="blocked")


_SCHEMA = {"user_id": {"type": "string", "required": True}}


def test_sign_batch_runs_detector_gate(monkeypatch) -> None:
    posts: list[dict[str, Any]] = []
    monkeypatch.setattr(
        _transport, "_post", lambda path, body: posts.append(body) or {"signatures": []}
    )
    _detectors.register_detector(_DenyDetector())
    raised: Exception | None = None
    try:
        _agent().sign_batch([{"action_type": "api:call", "context": {"x": 1}}])
    except Exception as exc:
        raised = exc
    assert isinstance(raised, DetectorBlockedError), raised
    assert posts == []


def test_sign_batch_runs_before_hook_redaction(monkeypatch) -> None:
    monkeypatch.setattr(_transport, "_mode", "full-payload")
    captured: dict[str, Any] = {}

    def fake_post(path: str, body: dict[str, Any]) -> dict[str, Any]:
        captured["body"] = body
        return {"signatures": []}

    monkeypatch.setattr(_transport, "_post", fake_post)
    hooks.register_before("*", lambda action, ctx: {**ctx, "prompt": "[redacted]"})
    _agent().sign_batch(
        [{"action_type": "api:call", "context": {"prompt": "secret-token"}}]
    )
    assert captured["body"]["actions"][0]["context"]["prompt"] == "[redacted]"
    assert "secret-token" not in json.dumps(captured["body"])


def test_sign_batch_enforces_context_schema(monkeypatch) -> None:
    posts: list[dict[str, Any]] = []
    monkeypatch.setattr(
        _transport, "_post", lambda path, body: posts.append(body) or {"signatures": []}
    )
    raised: Exception | None = None
    try:
        _agent().sign_batch(
            [{"action_type": "api:call", "context": {"user_id": 7}}],
            context_schema=_SCHEMA,
        )
    except Exception as exc:
        raised = exc
    assert isinstance(raised, AsqavValidationError), raised
    assert posts == []


def test_sign_batch_signs_valid_action_with_schema(monkeypatch) -> None:
    monkeypatch.setattr(_transport, "_mode", "full-payload")
    captured: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        _transport,
        "_post",
        lambda path, body: captured.append((path, body)) or {"signatures": []},
    )
    _agent().sign_batch(
        [{"action_type": "api:call", "context": {"user_id": "u1"}}],
        context_schema=_SCHEMA,
    )
    path, body = captured[0]
    assert path == "/agents/agt_123/sign-batch"
    assert body["actions"][0]["context"]["user_id"] == "u1"


def test_async_sign_runs_detector_gate(monkeypatch) -> None:
    called: list[str] = []

    async def fake_post(path: str, body: dict[str, Any]) -> dict[str, Any]:
        called.append(path)
        return _sign_response()

    monkeypatch.setattr(async_mod, "_async_post", fake_post)
    _detectors.register_detector(_DenyDetector())
    raised: Exception | None = None
    try:
        asyncio.run(_async_agent().sign("api:call", {"x": 1}))
    except Exception as exc:
        raised = exc
    assert isinstance(raised, DetectorBlockedError), raised
    assert called == []


def test_async_sign_runs_before_hook_redaction(monkeypatch) -> None:
    monkeypatch.setattr(_transport, "_mode", "full-payload")
    captured: dict[str, Any] = {}

    async def fake_post(path: str, body: dict[str, Any]) -> dict[str, Any]:
        captured["body"] = body
        return _sign_response()

    monkeypatch.setattr(async_mod, "_async_post", fake_post)
    hooks.register_before("*", lambda action, ctx: {**ctx, "prompt": "[redacted]"})
    asyncio.run(_async_agent().sign("api:call", {"prompt": "secret-token"}))
    assert captured["body"]["context"]["prompt"] == "[redacted]"
    assert "secret-token" not in json.dumps(captured["body"])


def test_async_sign_enforces_context_schema(monkeypatch) -> None:
    called: list[str] = []

    async def fake_post(path: str, body: dict[str, Any]) -> dict[str, Any]:
        called.append(path)
        return _sign_response()

    monkeypatch.setattr(async_mod, "_async_post", fake_post)
    raised: Exception | None = None
    try:
        asyncio.run(
            _async_agent().sign("api:call", {"user_id": 7}, context_schema=_SCHEMA)
        )
    except Exception as exc:
        raised = exc
    assert isinstance(raised, AsqavValidationError), raised
    assert called == []


def test_async_sign_signs_valid_action_with_schema(monkeypatch) -> None:
    monkeypatch.setattr(_transport, "_mode", "full-payload")
    captured: list[tuple[str, dict[str, Any]]] = []

    async def fake_post(path: str, body: dict[str, Any]) -> dict[str, Any]:
        captured.append((path, body))
        return _sign_response()

    monkeypatch.setattr(async_mod, "_async_post", fake_post)
    asyncio.run(
        _async_agent().sign("api:call", {"user_id": "u1"}, context_schema=_SCHEMA)
    )
    path, body = captured[0]
    assert path == "/agents/agt_123/sign"
    assert body["context"]["user_id"] == "u1"


# === CWE-345: verify_attestation binds to the cloud-attested payload ===


def _attestation(signatures: list[dict[str, Any]]) -> tuple[dict[str, Any], str]:
    content: dict[str, Any] = {
        "agent_id": "agt_att",
        "agent_name": "att-agent",
        "algorithm": "ML-DSA-65",
        "public_key": "pk_att",
        "total_signatures": len(signatures),
        "session_id": "sess_att",
        "signatures": signatures,
        "generated_at": "2026-12-31T00:00:00+00:00",
        "format_version": "1.0",
    }
    digest = hashlib.sha256(
        json.dumps(content, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    content["attestation_hash"] = digest
    content["attestation_signature"] = {
        "signature": "sig_b64",
        "signature_id": "sig_att",
        "verification_url": "https://verify/sig_att",
    }
    return content, digest


def _rehash(attestation: dict[str, Any]) -> str:
    content = {
        key: value
        for key, value in attestation.items()
        if key not in ("attestation_hash", "attestation_signature")
    }
    digest = hashlib.sha256(
        json.dumps(content, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    attestation["attestation_hash"] = digest
    return digest


def _verification(
    sig_id: str,
    payload: Any,
    *,
    action_type: str = "attestation:generate",
    verified: bool = True,
) -> VerificationResponse:
    return VerificationResponse(
        signature_id=sig_id,
        agent_id="agt_att",
        agent_name="att-agent",
        action_id="act_" + sig_id,
        action_type=action_type,
        payload=payload,
        signature="sig_b64",
        algorithm="ML-DSA-65",
        signed_at=1700000000.0,
        verified=verified,
        verification_url="https://verify/" + sig_id,
    )


def _mock_verify(monkeypatch, attested_hash: str) -> None:
    def fake_verify(sig_id: str) -> VerificationResponse:
        if sig_id == "sig_att":
            payload = {
                "attestation_hash": attested_hash,
                "agent_id": "agt_att",
                "session_id": "sess_att",
                "format": "json",
            }
            return _verification(sig_id, payload)
        return _verification(sig_id, {"k": "v"}, action_type="api:call")

    monkeypatch.setattr(_audit, "verify_signature", fake_verify)


def test_verify_attestation_accepts_cloud_attested_receipt(monkeypatch) -> None:
    signatures = [
        {
            "signature_id": "sig_member",
            "action_type": "api:call",
            "signed_at": "2026-12-31T00:00:00Z",
            "verification_url": "https://verify/sig_member",
        }
    ]
    attestation, digest = _attestation(signatures)
    _mock_verify(monkeypatch, digest)
    result = _audit.verify_attestation(attestation)
    assert result == {"valid": True, "signatures_checked": 1, "all_valid": True}


def test_verify_attestation_rejects_forged_payload_with_recomputed_hash(monkeypatch) -> None:
    signatures = [
        {
            "signature_id": "sig_member",
            "action_type": "api:call",
            "signed_at": "2026-12-31T00:00:00Z",
            "verification_url": "https://verify/sig_member",
        }
    ]
    attestation, original_hash = _attestation(signatures)
    _mock_verify(monkeypatch, original_hash)
    attestation["agent_name"] = "forged-agent"
    forged_hash = _rehash(attestation)
    assert forged_hash != original_hash
    result = _audit.verify_attestation(attestation)
    assert result["valid"] is False


def test_verify_attestation_empty_signatures_is_not_all_valid(monkeypatch) -> None:
    attestation, digest = _attestation([])
    _mock_verify(monkeypatch, digest)
    result = _audit.verify_attestation(attestation)
    assert result["signatures_checked"] == 0
    assert result["all_valid"] is False
