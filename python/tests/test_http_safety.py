"""asqav._http: https (http only to loopback), no redirects, one origin."""

from __future__ import annotations

import urllib.request

import pytest

from asqav import _http
from asqav.credentials import _DEFAULT_API_BASE as BASE
from tests._security_helpers import Resp, patch_opener
from tests.test_verifier_fetch_surface import _RedirectOnce


def _request() -> urllib.request.Request:
    return urllib.request.Request(BASE + "/agents", headers={"X-API-Key": "sk_test"})


def test_secure_url_rejects_plaintext_http_and_allows_loopback() -> None:
    with pytest.raises(ValueError, match="https"):
        _http.require_secure_url("http://api.example.test/api/v1")
    _http.require_secure_url("https://api.example.test/api/v1")
    _http.require_secure_url("http://127.0.0.1:8000/api/v1")


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("https://a.example:bad/x", "https://b.example:bad/x"),
        ("https://a.example:bad/x", "https://a.example:bad/x"),
        ("https://a.example:99999/x", "https://b.example:99999/x"),
        ("https://[a/x", "https://[b/x"),
        ("/x", "/y"),
        ("//a.example/x", "//a.example/y"),
        ("https://a.example/x", "https://b.example/x"),
        ("https://a.example/x", "http://a.example/x"),
        ("https://a.example/x", "https://a.example:444/x"),
    ],
)
def test_negctl_different_or_unreadable_origins_never_match(left: str, right: str) -> None:
    assert _http.same_origin(left, right) is False


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("https://a.example/x", "https://A.example:443/y"),
        ("http://127.0.0.1/x", "http://127.0.0.1:80/y"),
    ],
)
def test_default_ports_name_the_same_origin(left: str, right: str) -> None:
    assert _http.same_origin(left, right) is True


def test_open_no_redirect_refuses_3xx_status(monkeypatch) -> None:
    patch_opener(monkeypatch, lambda request: Resp(status=302))
    with pytest.raises(_http.RedirectRefused):
        _http.open_no_redirect(_request(), timeout=1)


def test_open_no_redirect_refuses_a_cross_origin_final_url(monkeypatch) -> None:
    patch_opener(monkeypatch, lambda request: Resp(final_url="https://other.example/agents"))
    with pytest.raises(_http.RedirectRefused):
        _http.open_no_redirect(_request(), timeout=1)


def test_open_no_redirect_returns_a_same_origin_body(monkeypatch) -> None:
    patch_opener(monkeypatch, lambda request: Resp(b"ok", final_url=request.full_url, status=200))
    assert _http.open_no_redirect(_request(), timeout=1) == b"ok"


@pytest.mark.parametrize(
    "location", [BASE + "/moved", "https://other.example/agents"], ids=["same-host", "cross-host"]
)
def test_open_no_redirect_never_sends_a_second_request(monkeypatch, location: str) -> None:
    server = _RedirectOnce(location)
    opener = urllib.request.build_opener(_http.NoRedirectHandler, server)
    monkeypatch.setattr(_http, "_NO_REDIRECT_OPENER", opener)
    with pytest.raises(_http.RedirectRefused):
        _http.open_no_redirect(_request(), timeout=1)
    assert server.opened == [BASE + "/agents"]
