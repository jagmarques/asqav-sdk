"""Fetch-surface guard: the verifier fetches only https same-host JSON (628 T3).

fetch_jwks rejects file:// and http:// with a scheme error (not a downstream
parse/network error), and the redirect handler refuses a hop to another host,
scheme or port while allowing one inside the same https origin.
"""

import email.message
import io
import json
import re
import sys
import urllib.request
import urllib.response

import pytest

from asqav.verifier.verify_receipt import (
    API_BASE,
    VerifierInputError,
    _SameHostRedirectHandler,
    fetch_jwks,
    main,
)
from tests._security_helpers import BAD_ID, ENCODED_ID, Resp, patch_opener


def test_file_url_rejected_as_scheme() -> None:
    """file:// must fail on the scheme, not on whatever the file parses to."""
    with pytest.raises(VerifierInputError, match=r"[Hh]ttps|scheme"):
        fetch_jwks("file:///etc/passwd")


def test_http_url_rejected_as_scheme() -> None:
    """http:// must fail on the scheme, even when nothing listens there."""
    with pytest.raises(VerifierInputError, match=r"[Hh]ttps|scheme"):
        fetch_jwks("http://127.0.0.1:1/.well-known/jwks.json", timeout=5)


def test_redirect_handler_refuses_cross_host() -> None:
    """A hop to another host raises instead of following."""
    handler = _SameHostRedirectHandler()
    req = urllib.request.Request("https://issuer.example/.well-known/jwks.json")
    with pytest.raises(VerifierInputError, match=r"[Cc]ross-host|redirect"):
        handler.redirect_request(
            req, None, 302, "Found", {}, "https://other.example/keys"
        )


def test_redirect_handler_allows_same_host() -> None:
    """A same-host hop still builds the follow-up request."""
    handler = _SameHostRedirectHandler()
    req = urllib.request.Request("https://issuer.example/.well-known/jwks.json")
    nxt = handler.redirect_request(
        req, None, 302, "Found", {}, "https://issuer.example/v2/keys"
    )
    assert nxt is not None
    assert re.search(r"issuer\.example/v2/keys", nxt.get_full_url())


class _RedirectOnce(urllib.request.HTTPSHandler):
    """Redirect the first request to location, then serve an empty directory."""

    handler_order = 100

    def __init__(self, location: str) -> None:
        super().__init__()
        self.location = location
        self.opened: list[str] = []

    def https_open(self, req):
        self.opened.append(req.full_url)
        code, headers = 200, email.message.Message()
        if len(self.opened) == 1:
            code, headers["Location"] = 302, self.location
        body = io.BytesIO(b'{"keys": []}')
        answer = urllib.response.addinfourl(body, headers, req.full_url, code)
        answer.msg = "Found"
        return answer

    http_open = https_open


def _fetch_redirected(monkeypatch, location: str) -> tuple[_RedirectOnce, str]:
    """Route fetch_jwks through a server that redirects to location."""
    server, build = _RedirectOnce(location), urllib.request.build_opener
    monkeypatch.setattr(urllib.request, "build_opener", lambda *own: build(*own, server))
    return server, "https://issuer.example/.well-known/jwks.json"


@pytest.mark.parametrize(
    ("location", "reason"),
    [
        ("http://issuer.example/keys", "non-https redirect"),
        ("https://issuer.example:8443/keys", "cross-port redirect"),
        ("https://issuer.example:0/keys", "cross-port redirect"),
        ("https://issuer.example:99999/keys", "unreadable redirect address"),
        ("https://issuer.example:abc/keys", "unreadable redirect address"),
    ],
    ids=["http", "port_8443", "port_0", "port_too_big", "port_text"],
)
def test_fetch_stays_inside_the_https_origin(monkeypatch, location: str, reason: str) -> None:
    """The fetch raises and sends no request to the redirect address."""
    server, url = _fetch_redirected(monkeypatch, location)
    with pytest.raises(VerifierInputError, match=reason):
        fetch_jwks(url)
    assert server.opened == [url]


@pytest.mark.parametrize("port", ["", ":443"], ids=["no_port", "port_443"])
def test_negctl_fetch_follows_a_redirect_inside_the_origin(monkeypatch, port: str) -> None:
    """NEGCTL: an absent port and 443 name one origin, so the hop is taken."""
    server, url = _fetch_redirected(monkeypatch, f"https://issuer.example{port}/v2/keys")
    try:
        got = fetch_jwks(url)
    except VerifierInputError as exc:
        got = str(exc)
    assert got == {"keys": []}
    assert server.opened == [url, f"https://issuer.example{port}/v2/keys"]


@pytest.fixture
def verify_id(monkeypatch, tmp_path):
    """Run --id against a server that answers about one signature."""
    jwks = tmp_path / "jwks.json"
    jwks.write_text('{"keys": []}')

    def run(asked: str, answered: str) -> tuple[int, list[str]]:
        body = json.dumps({"signature_id": answered}).encode()
        opened = patch_opener(monkeypatch, lambda request: Resp(body))
        monkeypatch.setattr(sys, "argv", ["verify_receipt", "--id", asked, "--jwks", str(jwks)])
        return main(), opened

    return run


def test_negctl_an_answer_about_another_signature_is_an_input_error(verify_id, capsys) -> None:
    code, opened = verify_id("sig_a", "sig_b")
    assert code == 2
    assert "asked for signature 'sig_a', got 'sig_b'" in capsys.readouterr().err
    assert opened == [f"{API_BASE}/verify/sig_a"]


def test_the_id_to_fetch_is_one_path_segment(verify_id, capsys) -> None:
    _code, opened = verify_id(BAD_ID, BAD_ID)
    assert opened == [f"{API_BASE}/verify/{ENCODED_ID}"]
    # The answer is taken and judged, an input error stops before this line
    assert "canonical bytes: sha256:" in capsys.readouterr().out


def test_negctl_a_dot_segment_as_the_id_sends_nothing(verify_id, capsys) -> None:
    code, opened = verify_id("..", "..")
    assert (code, opened) == (2, [])
    assert "'..' is not a signature id" in capsys.readouterr().err
