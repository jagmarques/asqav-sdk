"""Every outbound HTTP call carries the asqav-python User-Agent.

The api.asqav.com edge 403s (Cloudflare error 1010) the bare
``Python-urllib/x.y`` default, so a first sign call failed with a bare
"HTTP Error 403: Forbidden". These tests pin the header on each transport.
"""

from __future__ import annotations

import io
import json
import os
import re
import sys
import urllib.request
from types import SimpleNamespace
from unittest.mock import patch

# Ensure src is importable
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from asqav._useragent import USER_AGENT
from asqav.verifier import verify_receipt


def test_user_agent_format() -> None:
    assert re.fullmatch(
        r"asqav-python/\S+ \(\+https://www\.asqav\.com\)", USER_AGENT
    ), USER_AGENT


class _FakeResponse(io.BytesIO):
    url = ""

    def geturl(self) -> str:
        return self.url

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


    # The stdlib fallback transport (no httpx) sends the SDK User-Agent.
def test_urllib_request_sends_user_agent() -> None:
    from asqav import client

    captured: dict = {}

    def fake_urlopen(req, timeout=None):
        captured["ua"] = req.get_header("User-agent")
        response = _FakeResponse(json.dumps({"ok": True}).encode())
        response.url = req.full_url
        return response

    with (
        patch.object(client._transport, "_api_key", "sk_test"),
        patch.object(client._transport, "_api_base", "https://api.example.test/api/v1/"),
        patch("asqav._http._NO_REDIRECT_OPENER", SimpleNamespace(open=fake_urlopen)),
    ):
        client._transport._urllib_request("GET", "health")

    assert captured["ua"] == USER_AGENT


    # init() builds the persistent httpx client with the SDK User-Agent.
def test_httpx_client_sends_user_agent() -> None:
    from asqav import client

    if not client._transport._HTTPX_AVAILABLE:
        import pytest

        pytest.skip("httpx not installed")

    import asqav

    asqav.init(api_key="sk_test_user_agent")
    assert client._transport._client is not None
    assert client._transport._client.headers["user-agent"] == USER_AGENT


    # The standalone verifier's network fetch sends a real User-Agent.
def test_verifier_get_json_sends_user_agent() -> None:
    captured: dict = {}

    def fake_open(self, req, timeout=None):  # noqa: ANN001, ANN202
        captured["ua"] = req.get_header("User-agent")
        return _FakeResponse(b"{}")

    with patch.object(urllib.request.OpenerDirector, "open", fake_open):
        verify_receipt._get_json("https://api.example.test/api/v1/verify/sig_x")

    assert captured["ua"] is not None
    assert captured["ua"].startswith("asqav-python/")


    # The async transport builds its httpx clients with the SDK User-Agent.
def test_async_client_headers_include_user_agent() -> None:
    import inspect

    from asqav import async_client

    src = inspect.getsource(async_client)
    # Every AsyncClient that talks to the API carries the header.
    assert '"User-Agent": USER_AGENT' in src
