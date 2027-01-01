"""Both clients keep the API key on https and away from a redirect target."""

from __future__ import annotations

import asyncio
import urllib.error
import urllib.request
from unittest.mock import MagicMock

import httpx
import pytest

from asqav import async_client
from asqav.client import APIError, AsqavConnectionError, _transport, export_audit_csv
from tests._security_helpers import Resp, caught, patch_opener, redirecting_server

HTTPS_BASE = "https://api.example.test/api/v1"
HTTP_BASE = "http://api.example.test/api/v1"
LOOPBACK_BASE = "http://127.0.0.1:8000/api/v1"


@pytest.fixture(autouse=True)
def _api(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        "_api_base", "_explicit_api_base", "_client", "_mode", "_org_salt", "_timeout",
    ):
        monkeypatch.setattr(_transport, name, getattr(_transport, name))
    monkeypatch.setattr(_transport, "_api_key", "sk_test")
    monkeypatch.delenv("ASQAV_API_URL", raising=False)
    monkeypatch.delenv("ASQAV_API_BASE", raising=False)


def test_urllib_transport_refuses_http_before_sending_the_key(monkeypatch) -> None:
    opened = patch_opener(monkeypatch, lambda request: Resp())
    monkeypatch.setattr(_transport, "_api_base", HTTP_BASE)
    error = caught(lambda: _transport._urllib_request("GET", "/agents"))
    assert isinstance(error, ValueError) and "https" in str(error)
    assert opened == []


def _answering(seen: list[str]) -> httpx.MockTransport:
    def answer(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200, json={"ok": True})

    return httpx.MockTransport(answer)


@pytest.mark.parametrize(("base", "sent"), [(HTTP_BASE, 0), (LOOPBACK_BASE, 1)])
def test_httpx_transport_sends_the_key_over_http_only_to_loopback(
    monkeypatch, base: str, sent: int
) -> None:
    seen: list[str] = []
    client = httpx.Client(transport=_answering(seen), base_url=base)
    monkeypatch.setattr(_transport, "_client", client)
    monkeypatch.setattr(_transport, "_api_base", base)
    error = caught(lambda: _transport._get("/agents"))
    assert len(seen) == sent
    assert isinstance(error, ValueError) is (sent == 0)


@pytest.mark.parametrize(("base", "sent"), [(HTTP_BASE, 0), (LOOPBACK_BASE, 1)])
def test_async_client_sends_the_key_over_http_only_to_loopback(
    monkeypatch, base: str, sent: int
) -> None:
    seen: list[str] = []
    built: list[str] = []
    real = httpx.AsyncClient

    def build(**options: object) -> httpx.AsyncClient:
        built.append(str(options["base_url"]))
        return real(transport=_answering(seen), **options)

    monkeypatch.setattr(async_client.httpx, "AsyncClient", build)
    monkeypatch.setattr(_transport, "_api_base", base)
    error = caught(lambda: asyncio.run(async_client._async_get("/agents")))
    assert (len(built), len(seen)) == (sent, sent)
    assert isinstance(error, ValueError) is (sent == 0)


def test_urllib_transport_never_replays_the_key_to_a_redirect_target(monkeypatch) -> None:
    with redirecting_server() as (base, stolen):
        monkeypatch.setattr(_transport, "_api_base", base)
        error = caught(lambda: _transport._urllib_request("GET", "/agents"))
    assert stolen == []
    assert isinstance(error, APIError) and "refusing redirect" in str(error)


@pytest.mark.parametrize(
    ("bad", "error_type"),
    [({"base_url": HTTP_BASE}, ValueError), ({"timeout": "soon"}, ValueError)],
    ids=["http-base", "bad-timeout"],
)
def test_a_refused_init_keeps_the_settings_in_use(monkeypatch, bad, error_type) -> None:
    made: list[MagicMock] = []

    def factory(**_options: object) -> MagicMock:
        made.append(MagicMock())
        return made[-1]

    monkeypatch.setattr(_transport, "_HTTPX_AVAILABLE", True)
    monkeypatch.setattr(_transport.httpx, "Client", factory)
    _transport.init(api_key="sk_good", base_url=HTTPS_BASE)
    error = caught(lambda: _transport.init(api_key="sk_other", **bad))
    assert isinstance(error, error_type)
    assert (_transport._api_key, _transport._api_base) == ("sk_good", HTTPS_BASE)
    assert _transport._client is made[0]
    made[0].close.assert_not_called()
    _transport.init(api_key="sk_good")
    assert _transport._api_base == HTTPS_BASE


def test_csv_export_without_httpx_refuses_http_and_maps_a_network_fault(monkeypatch) -> None:
    def unreachable(request: urllib.request.Request) -> Resp:
        raise urllib.error.URLError("connection refused")

    opened = patch_opener(monkeypatch, unreachable)
    monkeypatch.setattr(_transport, "_HTTPX_AVAILABLE", False)
    monkeypatch.setattr(_transport, "_api_base", HTTP_BASE)
    error = caught(export_audit_csv)
    assert isinstance(error, ValueError) and opened == []
    monkeypatch.setattr(_transport, "_api_base", HTTPS_BASE)
    error = caught(export_audit_csv)
    assert isinstance(error, AsqavConnectionError) and len(opened) == 1
