"""Retried POSTs share one Idempotency-Key; init() closes the replaced client.
LocalQueue quotes agent_id, keeps files owner-only, claims items atomically."""

from __future__ import annotations

import asyncio
import os
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from asqav import async_client
from asqav.client import _transport
from asqav.client._errors import RateLimitError
from asqav.local import LocalQueue
from tests._security_helpers import HTTPS_BASE, record_clients


@pytest.fixture
def initialized(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """A transport set up with a mock httpx client; module state is restored."""
    client = MagicMock()
    monkeypatch.setattr(_transport, "_api_key", "sk_test")
    monkeypatch.setattr(_transport, "_api_base", HTTPS_BASE)
    monkeypatch.setattr(_transport, "_HTTPX_AVAILABLE", True)
    monkeypatch.setattr(_transport, "_client", client)
    monkeypatch.setattr("asqav.retry.time.sleep", lambda _s: None)
    return client


def _response(status: int, text: str = '{"ok": true}') -> MagicMock:
    resp = MagicMock()
    resp.status_code = status
    resp.text = text
    resp.json.return_value = {"ok": True}
    return resp


def _key(call: Any) -> str | None:
    headers = call.kwargs.get("headers") or {}
    return headers.get("Idempotency-Key")


def test_post_retry_reuses_one_idempotency_key(initialized: MagicMock) -> None:
    """A 503 then 200 sends the same non-empty key on both attempts."""
    initialized.post.side_effect = [_response(503, "busy"), _response(200)]
    assert _transport._post("/agents/a/sign", {"x": 1}) == {"ok": True}
    calls = initialized.post.call_args_list
    assert len(calls) == 2
    assert _key(calls[0]) and _key(calls[0]) == _key(calls[1])


def test_separate_posts_get_separate_keys(initialized: MagicMock) -> None:
    initialized.post.side_effect = [_response(200), _response(200)]
    _transport._post("/a", {})
    _transport._post("/b", {})
    first, second = initialized.post.call_args_list
    assert _key(first) and _key(second) and _key(first) != _key(second)


def test_get_carries_no_idempotency_key(initialized: MagicMock) -> None:
    initialized.get.return_value = _response(200)
    _transport._get("/health")
    assert _key(initialized.get.call_args) is None


def test_urllib_post_sends_idempotency_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_transport, "_api_key", "sk_test")
    monkeypatch.setattr(_transport, "_api_base", HTTPS_BASE)
    monkeypatch.setattr(_transport, "_client", None)
    seen: list[urllib.request.Request] = []

    def fake_urlopen(request: urllib.request.Request, timeout: float) -> Any:
        seen.append(request)
        resp = MagicMock()
        resp.read.return_value = b'{"ok": true}'
        resp.__enter__.return_value = resp
        resp.geturl.return_value = request.full_url
        return resp

    monkeypatch.setattr(
        "asqav._http._NO_REDIRECT_OPENER", SimpleNamespace(open=fake_urlopen)
    )
    _transport._post("/agents/create", {"name": "qa"})
    assert seen and seen[0].get_header("Idempotency-key")


def test_init_closes_the_client_it_replaces(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("_api_key", "_api_base", "_explicit_api_base", "_client", "_mode"):
        monkeypatch.setattr(_transport, name, getattr(_transport, name))
    monkeypatch.setattr(_transport, "_org_salt", _transport._org_salt)
    monkeypatch.setattr(_transport, "_timeout", _transport._timeout)
    made = record_clients(monkeypatch)
    _transport.init(api_key="sk_test", base_url=HTTPS_BASE)
    _transport.init(api_key="sk_test", base_url=HTTPS_BASE)
    assert len(made) == 2
    made[0].close.assert_called_once()
    made[1].close.assert_not_called()


def test_async_post_retry_reuses_one_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_transport, "_api_key", "sk_test")
    monkeypatch.setattr(_transport, "_api_base", HTTPS_BASE)

    async def no_sleep(_s: float) -> None:
        return None

    monkeypatch.setattr("asqav.retry.asyncio.sleep", no_sleep)
    keys: list[str | None] = []

    async def fake_send(client: Any, verb: str, base: str, path: str, **kw: Any) -> Any:
        keys.append((kw.get("headers") or {}).get("Idempotency-Key"))
        if len(keys) == 1:
            raise RateLimitError("slow down")
        return _response(200)

    monkeypatch.setattr(async_client, "_send", fake_send)
    assert asyncio.run(async_client._async_post("/agents/a/sign", {})) == {"ok": True}
    assert len(keys) == 2 and keys[0] and keys[0] == keys[1]


# --- LocalQueue ---


def test_sync_quotes_agent_id_in_path(tmp_path: Path) -> None:
    queue = LocalQueue(queue_dir=str(tmp_path))
    queue.enqueue("../admin?x=1#y", "act")
    with patch("asqav.client._transport._post", return_value={}) as post:
        queue.sync()
    assert post.call_args.args[0] == "/agents/..%2Fadmin%3Fx%3D1%23y/sign"


@pytest.mark.parametrize("agent_id", [".", ".."])
def test_sync_sends_nothing_for_a_dot_segment_agent_id(tmp_path: Path, agent_id: str) -> None:
    queue = LocalQueue(queue_dir=str(tmp_path))
    queue.enqueue(agent_id, "act")
    with patch("asqav.client._transport._post", return_value={}) as post:
        result = queue.sync()
    post.assert_not_called()
    assert (result["synced"], result["failed"], queue.count()) == (0, 1, 1)


@pytest.mark.parametrize("bad", ["", None, 7])
def test_enqueue_rejects_bad_agent_id(tmp_path: Path, bad: Any) -> None:
    with pytest.raises(ValueError):
        LocalQueue(queue_dir=str(tmp_path)).enqueue(bad, "act")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes")
def test_queue_dir_and_items_are_owner_only(tmp_path: Path) -> None:
    old = os.umask(0o022)
    try:
        queue = LocalQueue(queue_dir=str(tmp_path / "q"))
        item_id = queue.enqueue("agent_1", "act")
    finally:
        os.umask(old)
    assert (tmp_path / "q").stat().st_mode & 0o777 == 0o700
    assert (tmp_path / "q" / f"{item_id}.json").stat().st_mode & 0o777 == 0o600


def test_concurrent_sync_does_not_send_a_claimed_item(tmp_path: Path) -> None:
    """A second sync() running mid-send sees the item claimed and skips it."""
    queue = LocalQueue(queue_dir=str(tmp_path))
    queue.enqueue("agent_1", "act")
    calls: list[str] = []
    inner: dict[str, Any] = {}

    def post(path: str, data: dict) -> dict:
        calls.append(path)
        if len(calls) == 1:
            inner.update(LocalQueue(queue_dir=str(tmp_path)).sync())
        return {}

    with patch("asqav.client._transport._post", side_effect=post):
        result = queue.sync()
    assert len(calls) == 1
    assert result["synced"] == 1 and inner["total"] == 0
    assert list(tmp_path.iterdir()) == []


def test_failed_send_returns_item_to_queue(tmp_path: Path) -> None:
    queue = LocalQueue(queue_dir=str(tmp_path))
    queue.enqueue("agent_1", "act")
    with patch("asqav.client._transport._post", side_effect=RuntimeError("down")):
        assert queue.sync()["failed"] == 1
    assert queue.count() == 1
    assert not list(tmp_path.glob("*.inflight"))


def test_stale_claim_is_requeued_fresh_claim_is_not(tmp_path: Path) -> None:
    queue = LocalQueue(queue_dir=str(tmp_path))
    stale = queue.enqueue("agent_1", "act")
    fresh = queue.enqueue("agent_2", "act")
    for item_id in (stale, fresh):
        os.rename(tmp_path / f"{item_id}.json", tmp_path / f"{item_id}.json.inflight")
    old = time.time() - 3600
    os.utime(tmp_path / f"{stale}.json.inflight", (old, old))
    with patch("asqav.client._transport._post", return_value={}) as post:
        result = queue.sync()
    assert result["synced"] == 1
    assert post.call_args.args[0] == "/agents/agent_1/sign"
    assert (tmp_path / f"{fresh}.json.inflight").exists()
