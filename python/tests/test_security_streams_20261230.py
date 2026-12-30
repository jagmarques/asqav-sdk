"""Security regressions: redirect refusal, https base, JWKS cache, path ids."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any

import pytest
import yaml

from asqav import _http, cli_hook
from asqav.client import Agent, AsqavConnectionError
from asqav.client import _transport
from asqav.verifier.verify_receipt import (
    VerifierInputError,
    _SameHostRedirectHandler,
)

CI = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"


class _Resp:
    def __init__(self, body: bytes = b"{}", final_url: str | None = None) -> None:
        self._body = body
        self._final_url = final_url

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


def test_pr_workflow_jobs_never_target_self_hosted_runners() -> None:
    doc = yaml.safe_load(CI.read_text())
    for name, job in doc["jobs"].items():
        runs_on = str(job.get("runs-on"))
        assert "self-hosted" not in runs_on, f"{name} still uses a persistent runner"


def test_secure_url_rejects_plaintext_http_and_allows_loopback() -> None:
    with pytest.raises(ValueError, match="https"):
        _http.require_secure_url("http://api.example.test/api/v1")
    _http.require_secure_url("https://api.example.test/api/v1")
    _http.require_secure_url("http://127.0.0.1:8000/api/v1")


def test_transport_refuses_http_base_before_sending_key(monkeypatch) -> None:
    calls: list[str] = []

    def fake_urlopen(request: urllib.request.Request, timeout: float = 0) -> _Resp:
        calls.append(request.full_url)
        return _Resp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(_transport, "_api_key", "sk_test")
    monkeypatch.setattr(_transport, "_api_base", "http://api.example.test/api/v1")
    with pytest.raises(ValueError, match="https"):
        _transport._urllib_request("GET", "/agents")
    assert calls == []


def test_transport_refuses_cross_origin_final_url(monkeypatch) -> None:
    def fake_urlopen(request: urllib.request.Request, timeout: float = 0) -> _Resp:
        return _Resp(b"{}", final_url="https://other.example/api/v1/agents")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(_transport, "_api_key", "sk_test")
    monkeypatch.setattr(_transport, "_api_base", "https://api.example.test/api/v1")
    with pytest.raises(AsqavConnectionError, match="refusing redirect"):
        _transport._urllib_request("GET", "/agents")


def test_transport_allows_same_origin_https_response(monkeypatch) -> None:
    def fake_urlopen(request: urllib.request.Request, timeout: float = 0) -> _Resp:
        return _Resp(b'{"ok": true}', final_url="https://api.example.test/api/v1/agents")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(_transport, "_api_key", "sk_test")
    monkeypatch.setattr(_transport, "_api_base", "https://api.example.test/api/v1")
    assert _transport._urllib_request("GET", "/agents") == {"ok": True}


def test_countersign_encodes_signature_id_path_segment(monkeypatch) -> None:
    captured: list[str] = []

    def fake_post(path: str, data: dict[str, Any]) -> dict[str, Any]:
        captured.append(path)
        raise RuntimeError("stop")

    monkeypatch.setattr(_transport, "_post", fake_post)
    with pytest.raises(RuntimeError):
        _agent().countersign("../suspend")
    assert captured == ["/agents/agt_123/countersign/..%2Fsuspend"]


def test_jwks_fetch_rejects_http_base(monkeypatch) -> None:
    monkeypatch.setattr(_transport, "_api_base", "http://api.example.test/api/v1")
    called: list[str] = []

    def fake_urlopen(request: urllib.request.Request, timeout: float = 0) -> _Resp:
        called.append(request.full_url)
        return _Resp()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(ValueError, match="https"):
        cli_hook._fetch_jwks(1.0)
    assert called == []


def test_jwks_fetch_refuses_redirect_final_url(monkeypatch) -> None:
    monkeypatch.setattr(_transport, "_api_base", "https://api.example.test/api/v1")

    def fake_urlopen(request: urllib.request.Request, timeout: float = 0) -> _Resp:
        return _Resp(final_url="http://api.example.test/.well-known/jwks.json")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(_http.RedirectRefused):
        cli_hook._fetch_jwks(1.0)


def test_jwks_fetch_rejects_non_object_keys(monkeypatch) -> None:
    monkeypatch.setattr(_transport, "_api_base", "https://api.example.test/api/v1")

    def fake_urlopen(request: urllib.request.Request, timeout: float = 0) -> _Resp:
        return _Resp(json.dumps({"keys": "not-a-list"}).encode(), request.full_url)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(ValueError, match="keys"):
        cli_hook._fetch_jwks(1.0)


def test_jwks_cache_rejects_invalid_payload_without_replacing(monkeypatch, tmp_path) -> None:
    cache = tmp_path / "jwks.json"
    monkeypatch.setenv(cli_hook._JWKS_CACHE_ENV, str(cache))
    cli_hook._write_jwks_cache({"keys": [{"kid": "k-live"}]})
    before = cache.read_text()
    with pytest.raises(ValueError, match="keys"):
        cli_hook._write_jwks_cache({"keys": "bad"})
    assert cache.read_text() == before


@pytest.mark.parametrize(
    "newurl",
    [
        "http://issuer.example/.well-known/jwks.json",
        "https://other.example/.well-known/jwks.json",
        "https://issuer.example:444/.well-known/jwks.json",
    ],
)
def test_verifier_redirect_refuses_downgrade_port_or_host(newurl: str) -> None:
    handler = _SameHostRedirectHandler()
    req = urllib.request.Request("https://issuer.example/.well-known/jwks.json")
    with pytest.raises(VerifierInputError, match="redirect"):
        handler.redirect_request(req, None, 302, "Found", {}, newurl)
