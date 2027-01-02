"""Clients send the key over https, or http to loopback, to one origin."""

from __future__ import annotations

import asyncio
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from asqav import async_client
from asqav.client import (
    APIError,
    AsqavConnectionError,
    AsqavResponseError,
    _transport,
    export_audit_csv,
)
from tests._security_helpers import (
    HTTP_BASE,
    HTTPS_BASE,
    LOOPBACK_BASE,
    Resp,
    caught,
    isolate_transport,
    patch_opener,
    record_clients,
    redirecting_server,
)

OK_BODY = b'{"ok": true}'
CALLS: dict[str, Callable[[], Any]] = {
    "sync": lambda: _transport._get("/agents"),
    "async": lambda: asyncio.run(async_client._async_get("/agents")),
}


@pytest.fixture(autouse=True)
def _api(monkeypatch: pytest.MonkeyPatch) -> None:
    isolate_transport(monkeypatch)
    monkeypatch.setattr(_transport, "_api_key", "sk_test")


def test_urllib_transport_refuses_http_before_sending_the_key(monkeypatch) -> None:
    opened = patch_opener(monkeypatch, lambda request: Resp(final_url=request.full_url))
    monkeypatch.setattr(_transport, "_api_base", HTTP_BASE)
    error = caught(lambda: _transport._urllib_request("GET", "/agents"))
    assert isinstance(error, ValueError) and "https" in str(error)
    assert opened == []


class Wire:
    """The httpx clients the SDK builds and the requests they send."""

    def __init__(self) -> None:
        self.built: list[str] = []
        self.sent: list[tuple[str, str | None]] = []
        self.body = OK_BODY
        self.status = 200
        self.headers: dict[str, str] = {}

    def answer(self, request: httpx.Request) -> httpx.Response:
        self.sent.append((str(request.url), request.headers.get("X-API-Key")))
        return httpx.Response(self.status, headers=self.headers, content=self.body)

    def patch(self, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
        real = getattr(httpx, kind)

        def build(**options: Any) -> Any:
            self.built.append(kind)
            return real(transport=httpx.MockTransport(self.answer), **options)

        monkeypatch.setattr(httpx, kind, build)


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch) -> Wire:
    wire = Wire()
    wire.patch(monkeypatch, "Client")
    wire.patch(monkeypatch, "AsyncClient")
    monkeypatch.setattr(_transport, "_HTTPX_AVAILABLE", True)
    _transport.init(api_key="sk_test", base_url=LOOPBACK_BASE)
    assert wire.built == ["Client"]
    wire.built.clear()
    return wire


@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS)
def test_an_httpx_client_sends_the_key_over_http_to_loopback(
    wire: Wire, call: Callable[[], Any]
) -> None:
    assert call() == {"ok": True}
    assert wire.sent == [(f"{LOOPBACK_BASE}/agents", "sk_test")]


@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS)
def test_an_httpx_client_sends_nothing_over_http_to_another_host(
    monkeypatch, wire: Wire, call: Callable[[], Any]
) -> None:
    monkeypatch.setattr(_transport, "_api_base", HTTP_BASE)
    error = caught(call)
    assert isinstance(error, ValueError) and "https" in str(error)
    assert (wire.built, wire.sent) == ([], [])


@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS)
def test_an_answer_that_is_no_json_is_an_error(
    wire: Wire, call: Callable[[], Any]
) -> None:
    wire.body = b"<html>"
    assert isinstance(caught(call), AsqavResponseError)
    assert len(wire.sent) == 1


@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS)
def test_NEGCTL_a_redirect_with_a_valid_body_is_refused(
    wire: Wire, call: Callable[[], Any]
) -> None:
    wire.status, wire.headers = 302, {"Location": "https://other.example/steal"}
    error = caught(call)
    assert isinstance(error, APIError) and error.status_code == 302
    assert wire.sent == [(f"{LOOPBACK_BASE}/agents", "sk_test")]


def test_urllib_transport_takes_an_answer_only_from_its_own_origin(monkeypatch) -> None:
    monkeypatch.setattr(_transport, "_api_base", HTTPS_BASE)
    patch_opener(monkeypatch, lambda request: Resp(OK_BODY, request.full_url))
    assert _transport._urllib_request("GET", "/agents") == {"ok": True}
    patch_opener(monkeypatch, lambda request: Resp(OK_BODY, "https://other.example/agents"))
    error = caught(lambda: _transport._urllib_request("GET", "/agents"))
    assert isinstance(error, AsqavConnectionError) and "refusing redirect" in str(error)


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
    made = record_clients(monkeypatch)
    _transport.init(api_key="sk_good", base_url=HTTPS_BASE)
    error = caught(lambda: _transport.init(api_key="sk_other", **bad))
    assert isinstance(error, error_type)
    assert (_transport._api_key, _transport._api_base) == ("sk_good", HTTPS_BASE)
    assert _transport._client is made[0]
    made[0].close.assert_not_called()
    _transport.init(api_key="sk_good")
    assert _transport._api_base == HTTPS_BASE


def test_csv_export_on_httpx_maps_a_network_fault(monkeypatch) -> None:
    def unreachable(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    mock = httpx.MockTransport(unreachable)
    monkeypatch.setattr(_transport, "_api_base", HTTPS_BASE)
    monkeypatch.setattr(_transport, "_HTTPX_AVAILABLE", True)
    monkeypatch.setattr(_transport, "_client", httpx.Client(base_url=HTTPS_BASE, transport=mock))
    error = caught(export_audit_csv)
    assert isinstance(error, AsqavConnectionError) and "/export/csv" in str(error)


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
