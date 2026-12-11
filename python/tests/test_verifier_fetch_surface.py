"""Fetch-surface guard: the verifier fetches only https same-host JSON (628 T3).

fetch_jwks rejects file:// and http:// with a scheme error (not a downstream
parse/network error), and the redirect handler refuses cross-host hops while
allowing same-host ones.
"""

import re
import urllib.request
import urllib.response

import pytest

from asqav.verifier.verify_receipt import (
    VerifierInputError,
    _SameHostRedirectHandler,
    fetch_jwks,
)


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


@pytest.mark.parametrize(
    "target",
    [
        "http://issuer.example/.well-known/jwks.json",
        "https://issuer.example:8443/.well-known/jwks.json",
    ],
)
def test_redirect_handler_refuses_same_host_scheme_or_port_change(target) -> None:
    """A same-host hop to http or another port raises instead of following."""
    handler = _SameHostRedirectHandler()
    req = urllib.request.Request("https://issuer.example/.well-known/jwks.json")
    with pytest.raises(VerifierInputError, match=r"non-https|cross-port"):
        handler.redirect_request(req, None, 302, "Found", {}, target)


def test_redirect_handler_allows_explicit_default_port() -> None:
    """An explicit :443 names the same origin as the bare https host."""
    handler = _SameHostRedirectHandler()
    req = urllib.request.Request("https://issuer.example/.well-known/jwks.json")
    nxt = handler.redirect_request(
        req, None, 302, "Found", {}, "https://issuer.example:443/v2/keys"
    )
    assert nxt is not None


def test_fetch_never_follows_same_host_http_redirect(monkeypatch) -> None:
    """An https -> http hop raises and issues no follow-up request."""
    import email.message
    import io

    opened = []

    class _Redirecting(urllib.request.HTTPSHandler):
        def https_open(self, req):
            opened.append(req.full_url)
            hdrs = email.message.Message()
            hdrs["Location"] = "http://issuer.example/.well-known/jwks.json"
            resp = urllib.response.addinfourl(
                io.BytesIO(b""), hdrs, req.full_url, 302
            )
            resp.msg = "Found"
            return resp

    class _NoHttp(urllib.request.HTTPHandler):
        def http_open(self, req):
            opened.append(req.full_url)
            raise AssertionError("plaintext follow-up request issued")

    real_build = urllib.request.build_opener

    def _build(*handlers):
        return real_build(*handlers, _Redirecting, _NoHttp)

    monkeypatch.setattr(urllib.request, "build_opener", _build)
    with pytest.raises(VerifierInputError, match=r"non-https"):
        fetch_jwks("https://issuer.example/.well-known/jwks.json", timeout=5)
    assert opened == ["https://issuer.example/.well-known/jwks.json"]
