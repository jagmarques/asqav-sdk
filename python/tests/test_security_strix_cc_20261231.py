"""Strix security regressions: redirects, signing pipelines, attestations."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import urllib.request
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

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
from asqav.credentials import _DEFAULT_API_BASE as BASE
from tests._security_helpers import _Resp, make_agent
from tests.test_verifier_fetch_surface import _RedirectOnce

runner = CliRunner()
_BAD_ID = "../x?y=1"
_ENCODED_ID = "..%2Fx%3Fy%3D1"


def _agent() -> Agent:
    return make_agent()


def _patch_opener(monkeypatch, fake_open) -> None:
    monkeypatch.setattr(_http, "_NO_REDIRECT_OPENER", SimpleNamespace(open=fake_open))


def _start_server(handler: type[BaseHTTPRequestHandler]) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    Thread(target=server.serve_forever, daemon=True).start()
    return server


def _async_agent(agent_id: str = "agt_123") -> AsyncAgent:
    return AsyncAgent(
        agent_id=agent_id,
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


def _loopback_redirect_servers() -> tuple[ThreadingHTTPServer, ThreadingHTTPServer, list[dict[str, Any]]]:
    hits: list[dict[str, Any]] = []

    class Target(BaseHTTPRequestHandler):
        def _answer(self) -> None:
            hits.append(
                {
                    "path": self.path,
                    "auth": self.headers.get("Authorization"),
                    "key": self.headers.get("X-maintenance-key"),
                }
            )
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"emergency_halt": true}')

        do_GET = _answer
        do_POST = _answer
        do_PATCH = _answer
        do_DELETE = _answer

        def log_message(self, *_args: object) -> None:
            pass

    target = _start_server(Target)
    target_url = f"http://127.0.0.1:{target.server_address[1]}/steal"

    class Source(BaseHTTPRequestHandler):
        def _redirect(self) -> None:
            self.send_response(302)
            self.send_header("Location", target_url)
            self.end_headers()

        do_GET = _redirect
        do_POST = _redirect
        do_PATCH = _redirect
        do_DELETE = _redirect

        def log_message(self, *_args: object) -> None:
            pass

    source = _start_server(Source)
    return source, target, hits


def _stop_servers(*servers: ThreadingHTTPServer) -> None:
    for server in servers:
        server.shutdown()
        server.server_close()


def test_cli_session_request_refuses_cross_origin_redirect() -> None:
    source, target, hits = _loopback_redirect_servers()
    try:
        result = runner.invoke(
            app,
            ["org", "halt", "org_x", "--yes"],
            env={
                "ASQAV_SESSION_TOKEN": "jwt_x",
                "ASQAV_API_URL": f"http://127.0.0.1:{source.server_address[1]}/api/v1",
            },
        )
        assert result.exit_code == 1, result.output
        assert "refusing redirect" in result.output
        assert hits == []
    finally:
        _stop_servers(source, target)


def test_cli_maintenance_refuses_cross_origin_redirect() -> None:
    source, target, hits = _loopback_redirect_servers()
    try:
        with _saved_transport():
            result = runner.invoke(
                app,
                ["migrate", "run", "v3-22"],
                env={
                    "ASQAV_API_KEY": "sk_test",
                    "ASQAV_MAINTENANCE_KEY": "mk_test",
                    "ASQAV_API_URL": f"http://127.0.0.1:{source.server_address[1]}/api/v1",
                },
            )
        assert result.exit_code == 1, result.output
        assert "refusing redirect" in result.output
        assert hits == []
    finally:
        _stop_servers(source, target)


def test_cli_maintenance_refuses_insecure_http_base(monkeypatch) -> None:
    calls: list[str] = []

    def fake_open(request: urllib.request.Request, timeout: float | None = None) -> _Resp:
        calls.append(request.full_url)
        return _Resp()

    _patch_opener(monkeypatch, fake_open)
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

    def fake_open(request: urllib.request.Request, timeout: float | None = None) -> _Resp:
        return _Resp(b"%PDF", "https://evil.example/x")

    _patch_opener(monkeypatch, fake_open)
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
    _patch_opener(
        monkeypatch,
        lambda request, timeout=None: _Resp(b"", "https://evil.example/x"),
    )
    result = runner.invoke(app, ["doctor"], env={"ASQAV_API_KEY": ""})
    assert result.exit_code == 1, result.output
    assert "refusing redirect" in result.output


def test_open_no_redirect_refuses_3xx_status(monkeypatch) -> None:
    _patch_opener(monkeypatch, lambda request, timeout=None: _Resp(status=302))
    request = urllib.request.Request(BASE + "/agents", headers={"X-API-Key": "sk_test"})
    raised: Exception | None = None
    try:
        _http.open_no_redirect(request, timeout=1)
    except Exception as exc:
        raised = exc
    assert isinstance(raised, _http.RedirectRefused), raised


@pytest.mark.parametrize(
    "location",
    [
        "https://api.asqav.com/api/v1/agents",
        "https://evil.example/steal",
    ],
    ids=["same-host", "cross-host"],
)
def test_real_opener_refuses_302_without_second_request(monkeypatch, location: str) -> None:
    server = _RedirectOnce(location)
    opener = urllib.request.build_opener(_http.NoRedirectHandler, server)
    monkeypatch.setattr(_http, "_NO_REDIRECT_OPENER", opener)
    request = urllib.request.Request(BASE + "/agents", headers={"X-API-Key": "sk_test"})
    with pytest.raises(_http.RedirectRefused):
        _http.open_no_redirect(request, timeout=1)
    assert server.opened == [BASE + "/agents"]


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


def test_sign_batch_blocked_action_raises_before_any_post(monkeypatch) -> None:
    posts: list[dict[str, Any]] = []
    monkeypatch.setattr(
        _transport, "_post", lambda path, body: posts.append(body) or {"signatures": []}
    )

    class _FlagDetector:
        name = "deny-flagged"

        def inspect(self, action_type: str, context: dict[str, Any]) -> DetectorResult:
            blocked = bool(context.get("blocked"))
            return DetectorResult(
                allow=not blocked,
                confidence=1.0,
                labels=["secret"] if blocked else [],
                reason="blocked" if blocked else "ok",
            )

    _detectors.register_detector(_FlagDetector())
    raised: Exception | None = None
    try:
        _agent().sign_batch(
            [
                {"action_type": "api:call", "context": {"x": 1}},
                {"action_type": "api:call", "context": {"blocked": True}},
            ]
        )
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


def test_async_sign_dispatches_before_and_after_hooks_once(monkeypatch) -> None:
    async def fake_post(path: str, body: dict[str, Any]) -> dict[str, Any]:
        return _sign_response()

    monkeypatch.setattr(async_mod, "_async_post", fake_post)
    calls: list[str] = []
    hooks.register_before("*", lambda action, ctx: calls.append("before") or None)
    hooks.register_after("*", lambda response: calls.append("after"))
    asyncio.run(_async_agent().sign("api:call", {"x": 1}))
    assert calls == ["before", "after"]


def test_sign_batch_dispatches_hooks_per_delivered_item(monkeypatch) -> None:
    monkeypatch.setattr(
        _transport,
        "_post",
        lambda path, body: {"signatures": [_sign_response(), None]},
    )
    calls: list[str] = []
    hooks.register_before("*", lambda action, ctx: calls.append("before") or None)
    hooks.register_after("*", lambda response: calls.append("after"))
    results = _agent().sign_batch(
        [
            {"action_type": "api:call", "context": {}},
            {"action_type": "api:call", "context": {}},
        ]
    )
    assert len(results) == 2 and results[1] is None
    assert calls == ["before", "before", "after"]


@pytest.mark.parametrize("target", ["get", "sign", "countersign", "end_session"])
def test_async_client_path_ids_are_percent_encoded(monkeypatch, target: str) -> None:
    captured: list[str] = []

    async def fake_get(path: str) -> dict[str, Any]:
        captured.append(path)
        raise RuntimeError("stop")

    async def fake_post(path: str, data: dict[str, Any]) -> dict[str, Any]:
        captured.append(path)
        raise RuntimeError("stop")

    async def fake_patch(path: str, data: dict[str, Any]) -> dict[str, Any]:
        captured.append(path)
        raise RuntimeError("stop")

    monkeypatch.setattr(async_mod, "_async_get", fake_get)
    monkeypatch.setattr(async_mod, "_async_post", fake_post)
    monkeypatch.setattr(async_mod, "_async_patch", fake_patch)
    with pytest.raises(RuntimeError):
        if target == "get":
            asyncio.run(AsyncAgent.get(_BAD_ID))
        elif target == "sign":
            asyncio.run(_async_agent(agent_id=_BAD_ID).sign("api:call", {}))
        elif target == "countersign":
            asyncio.run(_async_agent(agent_id=_BAD_ID).countersign(_BAD_ID))
        else:
            agent = _async_agent()
            agent._session_id = _BAD_ID
            asyncio.run(agent.end_session())
    assert len(captured) == 1
    assert _ENCODED_ID in captured[0]
    assert "../" not in captured[0]


def test_async_preflight_encodes_agent_id(monkeypatch) -> None:
    paths: list[str] = []

    async def fake_get(path: str) -> dict[str, Any]:
        paths.append(path)
        raise RuntimeError("stop")

    monkeypatch.setattr(async_mod, "_async_get", fake_get)
    result = asyncio.run(_async_agent(agent_id=_BAD_ID).preflight("api:call"))
    assert result.cleared is False
    assert paths[0] == f"/agents/{_ENCODED_ID}/status"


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
    agent_id: str = "agt_att",
) -> VerificationResponse:
    return VerificationResponse(
        signature_id=sig_id,
        agent_id=agent_id,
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


@pytest.mark.parametrize(
    "variant",
    ["unverified", "wrong-action", "wrong-agent", "wrong-session", "no-hash"],
)
def test_verify_attestation_rejects_each_unbound_receipt(monkeypatch, variant: str) -> None:
    signatures = [
        {
            "signature_id": "sig_member",
            "action_type": "api:call",
            "signed_at": "2026-12-31T00:00:00Z",
            "verification_url": "https://verify/sig_member",
        }
    ]
    attestation, digest = _attestation(signatures)
    payload: dict[str, Any] = {
        "attestation_hash": digest,
        "agent_id": "agt_att",
        "session_id": "sess_att",
        "format": "json",
    }
    response: dict[str, Any] = {
        "action_type": "attestation:generate",
        "verified": True,
        "agent_id": "agt_att",
    }
    if variant == "unverified":
        response["verified"] = False
    elif variant == "wrong-action":
        response["action_type"] = "api:call"
    elif variant == "wrong-agent":
        response["agent_id"] = "agt_other"
    elif variant == "wrong-session":
        payload["session_id"] = "sess_other"
    else:
        payload.pop("attestation_hash")

    def fake_verify(sig_id: str) -> VerificationResponse:
        if sig_id == "sig_att":
            return _verification(sig_id, payload, **response)
        return _verification(sig_id, {"k": "v"}, action_type="api:call")

    monkeypatch.setattr(_audit, "verify_signature", fake_verify)
    result = _audit.verify_attestation(attestation)
    assert result["valid"] is False, variant


def test_verify_attestation_hash_only_round_trip_and_tamper(monkeypatch) -> None:
    signed: dict[str, Any] = {}

    class _SigningAgent:
        agent_id = "agt_att"
        name = "att-agent"
        algorithm = "ML-DSA-65"
        public_key = "pk_att"

        def sign(
            self,
            action_type: str,
            context: dict[str, Any],
            *,
            result: Any = None,
            **_extra: Any,
        ) -> Any:
            signed["action_type"] = action_type
            signed["context"] = context
            doc = dict(result)
            signed["doc"] = doc
            signed["result_digest"] = _audit._digest_result_value(doc)
            return SimpleNamespace(
                signature="sig_b64",
                signature_id="sig_att",
                verification_url="https://verify/sig_att",
            )

    monkeypatch.setattr(
        _audit, "Agent", SimpleNamespace(get=lambda agent_id: _SigningAgent())
    )
    attestation = _audit.generate_attestation("agt_att")
    assert signed["action_type"] == "attestation:generate"
    assert attestation["attestation_hash"] == _audit._attestation_hash_of(
        _audit._attestation_content(attestation)
    )

    def fake_verify(sig_id: str) -> VerificationResponse:
        if sig_id == "sig_att":
            payload = {"agent_id": "agt_att", "result_digest": signed["result_digest"]}
            return _verification(sig_id, payload)
        return _verification(sig_id, {"k": "v"}, action_type="api:call")

    monkeypatch.setattr(_audit, "verify_signature", fake_verify)
    assert _audit.verify_attestation(attestation)["valid"] is True

    tampered = dict(attestation)
    tampered["agent_name"] = "forged-agent"
    _rehash(tampered)
    assert _audit.verify_attestation(tampered)["valid"] is False


# === CLI path encoding, digest validation and insecure-base guards ===

_TRANSPORT_GLOBALS = (
    "_api_key",
    "_api_base",
    "_explicit_api_base",
    "_client",
    "_mode",
    "_org_salt",
    "_timeout",
)


@contextlib.contextmanager
def _saved_transport() -> Iterator[None]:
    saved = {name: getattr(_transport, name) for name in _TRANSPORT_GLOBALS}
    _transport._explicit_api_base = None
    try:
        yield
    finally:
        client = _transport._client
        for name, value in saved.items():
            setattr(_transport, name, value)
        if client is not None and client is not saved["_client"]:
            with contextlib.suppress(Exception):
                client.close()


@pytest.mark.parametrize("digest", ["sha256:x/../../agents", "sha256:a?b"])
def test_cli_audit_pack_policy_refuses_malformed_digest(monkeypatch, digest) -> None:
    get = MagicMock()
    monkeypatch.setattr(_transport, "_get", get)
    monkeypatch.setattr("asqav.init", lambda *a, **k: None)
    result = runner.invoke(
        app, ["audit-pack", "policy", digest], env={"ASQAV_API_KEY": "sk_test"}
    )
    assert result.exit_code == 1
    assert "sha256:<64-hex>" in result.output
    assert not get.called


def test_cli_audit_pack_policy_accepts_uppercase_bare_digest(monkeypatch) -> None:
    seen: list[str] = []
    monkeypatch.setattr(_transport, "_get", lambda path: seen.append(path) or {})
    monkeypatch.setattr("asqav.init", lambda *a, **k: None)
    result = runner.invoke(
        app, ["audit-pack", "policy", "A" * 64], env={"ASQAV_API_KEY": "sk_test"}
    )
    assert result.exit_code == 0, result.output
    assert seen == [f"/audit-pack/policy/sha256:{'a' * 64}"]


def test_cli_sdk_init_refuses_insecure_api_base(monkeypatch) -> None:
    calls: list[Any] = []
    monkeypatch.setattr(_transport, "_patch", lambda *a, **k: calls.append(a))
    monkeypatch.setenv("ASQAV_API_KEY", "sk_test")
    monkeypatch.setenv("ASQAV_API_URL", "http://api.example.test")
    with _saved_transport():
        result = runner.invoke(app, ["sessions", "end", "sess_1"])
    assert result.exit_code == 1
    assert "https is required" in result.output
    assert calls == []


def test_cli_org_halt_refuses_dot_segment_without_request(monkeypatch) -> None:
    opened = MagicMock()
    monkeypatch.setattr(_http, "open_no_redirect", opened)
    monkeypatch.setenv("ASQAV_SESSION_TOKEN", "jwt_admin")
    result = runner.invoke(app, ["org", "halt", "..", "--yes"])
    assert result.exit_code == 1
    assert "refusing path identifier" in result.output
    assert not opened.called


@pytest.mark.parametrize("with_key", [True, False], ids=["with-key", "without-key"])
def test_cli_doctor_insecure_api_base_still_runs_later_checks(
    monkeypatch, with_key
) -> None:
    monkeypatch.setenv("ASQAV_API_URL", "http://api.example.test")
    opened = MagicMock()
    _patch_opener(monkeypatch, opened)
    if not with_key:
        monkeypatch.setattr(_transport, "_api_base", "http://api.example.test")
    env = {"ASQAV_API_KEY": "sk_test" if with_key else ""}
    with _saved_transport():
        result = runner.invoke(app, ["doctor"], env=env)
    assert result.exit_code == 1
    assert "API edge probe refused" in result.output
    assert "SDK version" in result.output
    assert "All checks passed" not in result.output
    assert not opened.called


_ENCODED_CASES = [
    pytest.param(
        ("sessions", "end", _BAD_ID), "_patch", f"/sessions/{_ENCODED_ID}", id="sessions"
    ),
    pytest.param(
        ("policies", "delete", _BAD_ID), "_delete", f"/policies/{_ENCODED_ID}", id="policies"
    ),
    pytest.param(
        ("webhooks", "delete", _BAD_ID),
        "_delete",
        f"/alerts/webhooks/{_ENCODED_ID}",
        id="webhooks",
    ),
    pytest.param(
        ("payloads", "erase", _BAD_ID, "--yes"),
        "_delete",
        f"/signatures/payloads/{_ENCODED_ID}",
        id="payloads",
    ),
    pytest.param(
        ("org", "set-compliance-strict", _BAD_ID, "--enable"),
        "_patch",
        f"/orgs/{_ENCODED_ID}",
        id="orgs",
    ),
    pytest.param(
        ("org", "halt", _BAD_ID, "--yes"),
        "session",
        f"/orgs/{_ENCODED_ID}/emergency-halt",
        id="org-halt",
    ),
    pytest.param(
        ("org", "resume", _BAD_ID),
        "session",
        f"/orgs/{_ENCODED_ID}/emergency-halt/deactivate",
        id="org-resume",
    ),
    pytest.param(
        ("keys", "revoke", _BAD_ID, "--yes"), "session", f"/keys/{_ENCODED_ID}", id="keys"
    ),
    pytest.param(
        ("compliance", "download", _BAD_ID, "-o", "{out}"),
        "download",
        f"/compliance-reports/{_ENCODED_ID}/download",
        id="report-download",
    ),
]


@pytest.mark.parametrize(("argv", "kind", "expected"), _ENCODED_CASES)
def test_cli_path_ids_are_percent_encoded(
    monkeypatch, tmp_path, argv, kind, expected
) -> None:
    seen: list[str] = []
    monkeypatch.setattr("asqav.init", lambda *a, **k: None)
    monkeypatch.setenv("ASQAV_SESSION_TOKEN", "jwt_admin")

    def fake_open(request, timeout=None):
        seen.append(str(request.full_url))
        return b"%PDF-1.4" if kind == "download" else b"{}"

    if kind in {"_patch", "_delete"}:
        monkeypatch.setattr(
            _transport, kind, lambda *args, **kw: seen.append(args[0]) or {}
        )
    else:
        monkeypatch.setattr(_http, "open_no_redirect", fake_open)
    out = str(tmp_path / "report.pdf")
    argv = [out if part == "{out}" else part for part in argv]
    result = runner.invoke(app, argv, env={"ASQAV_API_KEY": "sk_test"})
    assert result.exit_code == 0, result.output
    assert len(seen) == 1
    assert expected in seen[0]
