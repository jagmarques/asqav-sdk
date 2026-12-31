"""Shared doubles for the 31 Dec security regression suites."""

from __future__ import annotations

from dataclasses import replace

from asqav.client import Agent

from tests.test_client_hash_mode import _make_agent


class _Resp:
    def __init__(
        self,
        body: bytes = b"{}",
        final_url: str | None = None,
        status: int | None = None,
    ) -> None:
        self._body = body
        self._final_url = final_url
        self.status = status

    def __enter__(self) -> "_Resp":
        return self

    def __exit__(self, *_args: object) -> bool:
        return False

    def read(self) -> bytes:
        return self._body

    def geturl(self) -> str:
        return self._final_url or ""


def make_agent() -> Agent:
    return replace(_make_agent(), agent_id="agt_123")
