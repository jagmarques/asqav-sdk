"""Shared doubles for the URL, redirect and path-id suites."""

from __future__ import annotations

import urllib.request
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import fields, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import Any
from unittest.mock import MagicMock

import pytest

from asqav._private_fs import POSIX_MODES
from asqav.async_client import AsyncAgent
from asqav.client import Agent, _transport
from tests.test_client_hash_mode import _make_agent

#: One id that would add a route and a query, and the segment it must become
BAD_ID = "../x?y=1"
ENCODED_ID = "..%2Fx%3Fy%3D1"

HTTPS_BASE = "https://api.example.test/api/v1"
HTTP_BASE = "http://api.example.test/api/v1"
LOOPBACK_BASE = "http://127.0.0.1:8000/api/v1"

posix_only = pytest.mark.skipif(not POSIX_MODES, reason="POSIX file modes")


class Resp:
    def __init__(
        self,
        body: bytes = b"{}",
        final_url: str | None = None,
        status: int | None = None,
    ) -> None:
        self._body = body
        self.final_url = final_url
        self.status = status

    def __enter__(self) -> Resp:
        return self

    def __exit__(self, *_args: object) -> bool:
        return False

    def read(self) -> bytes:
        return self._body

    def geturl(self) -> str | None:
        return self.final_url


def make_agent(agent_id: str = "agt_123") -> Agent:
    return replace(_make_agent(), agent_id=agent_id)


def make_async_agent(agent_id: str = "agt_123") -> AsyncAgent:
    agent = make_agent(agent_id)
    return AsyncAgent(**{f.name: getattr(agent, f.name) for f in fields(agent) if f.init})


def caught(call: Callable[[], Any]) -> Exception | None:
    """The exception call raises, or None, so a test can assert on it."""
    try:
        call()
    except Exception as exc:
        return exc
    return None


def isolate_transport(monkeypatch) -> None:
    """Let a test run init(): settings return, the saved client stays open."""
    for name in ("_api_base", "_mode", "_org_salt", "_timeout"):
        monkeypatch.setattr(_transport, name, getattr(_transport, name))
    for name in ("_client", "_api_key", "_explicit_api_base"):
        monkeypatch.setattr(_transport, name, None)
    monkeypatch.delenv("ASQAV_API_URL", raising=False)
    monkeypatch.delenv("ASQAV_API_BASE", raising=False)


def record_clients(monkeypatch) -> list[MagicMock]:
    """Let init() build mock httpx clients and return them in build order."""
    made: list[MagicMock] = []

    def build(**_options: object) -> MagicMock:
        made.append(MagicMock())
        return made[-1]

    monkeypatch.setattr(_transport, "_HTTPX_AVAILABLE", True)
    monkeypatch.setattr(_transport.httpx, "Client", build)
    return made


def patch_opener(monkeypatch, answer: Callable[[urllib.request.Request], Resp]) -> list[str]:
    """Answer every urllib call without a network and return the URLs opened."""
    opened: list[str] = []

    def fake_open(_self: object, request: Any, *_args: Any, **_kwargs: Any) -> Resp:
        opened.append(request.full_url)
        response = answer(request)
        if response.final_url is None:
            response.final_url = request.full_url
        return response

    monkeypatch.setattr(urllib.request.OpenerDirector, "open", fake_open)
    return opened


def _start_server(answer: Callable[[BaseHTTPRequestHandler], None]) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def _answer(self) -> None:
            answer(self)

        do_GET = do_POST = do_PATCH = do_DELETE = _answer

        def log_message(self, *_args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    Thread(target=server.serve_forever, daemon=True).start()
    return server


@contextmanager
def redirecting_server() -> Iterator[tuple[str, list[dict[str, str]]]]:
    """A loopback API that redirects to a second host, and what it received."""
    hits: list[dict[str, str]] = []

    def steal(handler: BaseHTTPRequestHandler) -> None:
        hits.append({name.lower(): value for name, value in handler.headers.items()})
        handler.send_response(200)
        handler.end_headers()
        handler.wfile.write(b"{}")

    target = _start_server(steal)

    def redirect(handler: BaseHTTPRequestHandler) -> None:
        handler.send_response(302)
        handler.send_header("Location", f"http://127.0.0.1:{target.server_address[1]}/steal")
        handler.end_headers()

    source = _start_server(redirect)
    try:
        yield f"http://127.0.0.1:{source.server_address[1]}", hits
    finally:
        for server in (source, target):
            server.shutdown()
            server.server_close()
