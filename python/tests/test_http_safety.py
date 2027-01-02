"""asqav._http: https (http only to loopback), no redirects, one origin."""

from __future__ import annotations

import urllib.request
from types import SimpleNamespace

import pytest

from asqav import _http
from asqav.credentials import _DEFAULT_API_BASE as BASE
from tests._security_helpers import (
    HTTP_BASE,
    HTTPS_BASE,
    LOOPBACK_BASE,
    Resp,
    caught,
    patch_opener,
)
from tests.test_verifier_fetch_surface import _RedirectOnce


def _request() -> urllib.request.Request:
    return urllib.request.Request(BASE + "/agents", headers={"X-API-Key": "sk_test"})


def test_secure_url_rejects_plaintext_http_and_allows_loopback() -> None:
    with pytest.raises(ValueError, match="https"):
        _http.require_secure_url(HTTP_BASE)
    _http.require_secure_url(HTTPS_BASE)
    _http.require_secure_url(LOOPBACK_BASE)


@pytest.mark.parametrize(
    "url",
    [
        "https://",
        "https:///api/v1",
        "https://:443/api/v1",
        "https://api example.test/api/v1",
        "https://api%2Eexample.test/api/v1",
        "https://api.example.test:bad/api/v1",
        "https://api.example.test:99999/api/v1",
        "http://127.0.0.1:99999/api/v1",
    ],
)
def test_negctl_a_url_without_a_valid_host_and_port_is_refused(url: str) -> None:
    error = caught(lambda: _http.require_secure_url(url))
    assert isinstance(error, ValueError) and "no valid scheme, host and port" in str(error)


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


class _Answer:
    """A successful answer that records whether its body was read."""

    status = 200
    was_read = False

    def __enter__(self) -> _Answer:
        return self

    def __exit__(self, *_args: object) -> bool:
        return False

    def read(self) -> bytes:
        self.was_read = True
        return b"ok"


@pytest.mark.parametrize(
    "place",
    [{}, {"geturl": lambda: ""}, {"geturl": lambda: 7}],
    ids=["missing", "empty", "not-text"],
)
def test_negctl_an_answer_from_an_unknown_origin_is_not_read(monkeypatch, place: dict) -> None:
    answer = _Answer()
    vars(answer).update(place)
    opener = SimpleNamespace(open=lambda *_args, **_kwargs: answer)
    monkeypatch.setattr(_http, "_NO_REDIRECT_OPENER", opener)
    error = caught(lambda: _http.open_no_redirect(_request(), timeout=1))
    assert isinstance(error, _http.RedirectRefused)
    assert answer.was_read is False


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
