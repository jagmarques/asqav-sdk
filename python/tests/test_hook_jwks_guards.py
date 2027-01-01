"""The hook takes JWKS in one hop over https, or over http from loopback."""

from __future__ import annotations

import json
import time
from typing import Any

import pytest

from asqav import _http, cli_hook
from asqav.client import _transport
from tests._security_helpers import (
    HTTP_BASE,
    HTTPS_BASE,
    LOOPBACK_BASE,
    Resp,
    caught,
    patch_opener,
)

GOOD_KEY = {"kid": "k-live"}
BAD_KEYS = [pytest.param("bad", id="not-a-list"), pytest.param([GOOD_KEY, "bad"], id="bad-entry")]


@pytest.fixture(autouse=True)
def _https_base(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_transport, "_api_base", HTTPS_BASE)


def test_jwks_fetch_refuses_an_http_base(monkeypatch) -> None:
    monkeypatch.setattr(_transport, "_api_base", HTTP_BASE)
    opened = patch_opener(monkeypatch, lambda request: Resp(b'{"keys": []}'))
    error = caught(lambda: cli_hook._fetch_jwks(1.0))
    assert isinstance(error, ValueError) and "https" in str(error)
    assert opened == []


def test_jwks_fetch_accepts_http_to_loopback(monkeypatch) -> None:
    monkeypatch.setattr(_transport, "_api_base", LOOPBACK_BASE)
    body = json.dumps({"keys": [GOOD_KEY]}).encode()
    opened = patch_opener(monkeypatch, lambda request: Resp(body, request.full_url))
    assert cli_hook._fetch_jwks(1.0) == {"keys": [GOOD_KEY]}
    assert opened == ["http://127.0.0.1:8000/.well-known/jwks.json"]


def test_jwks_fetch_refuses_an_answer_from_another_origin(monkeypatch) -> None:
    other = "http://api.example.test/.well-known/jwks.json"
    patch_opener(monkeypatch, lambda request: Resp(b'{"keys": []}', other))
    error = caught(lambda: cli_hook._fetch_jwks(1.0))
    assert isinstance(error, _http.RedirectRefused) and "refusing redirect" in str(error)


@pytest.mark.parametrize("keys", BAD_KEYS)
def test_jwks_fetch_refuses_keys_that_are_not_objects(monkeypatch, keys: Any) -> None:
    body = json.dumps({"keys": keys}).encode()
    patch_opener(monkeypatch, lambda request: Resp(body, request.full_url))
    error = caught(lambda: cli_hook._fetch_jwks(1.0))
    assert isinstance(error, ValueError) and "keys" in str(error)


def test_jwks_fetch_returns_a_list_of_key_objects(monkeypatch) -> None:
    body = json.dumps({"keys": [GOOD_KEY]}).encode()
    patch_opener(monkeypatch, lambda request: Resp(body, request.full_url))
    assert cli_hook._fetch_jwks(1.0) == {"keys": [GOOD_KEY]}


@pytest.mark.parametrize("keys", BAD_KEYS)
def test_a_bad_key_list_never_replaces_the_cache(monkeypatch, tmp_path, keys: Any) -> None:
    cache = tmp_path / "jwks.json"
    monkeypatch.setenv(cli_hook._JWKS_CACHE_ENV, str(cache))
    cli_hook._write_jwks_cache({"keys": [GOOD_KEY]})
    before = cache.read_text()
    error = caught(lambda: cli_hook._write_jwks_cache({"keys": keys}))
    assert isinstance(error, ValueError) and "keys" in str(error)
    assert cache.read_text() == before
    assert cli_hook._read_jwks_cache() == {"keys": [GOOD_KEY]}


@pytest.mark.parametrize("keys", BAD_KEYS)
def test_a_fresh_cache_with_a_bad_key_list_is_not_used(monkeypatch, tmp_path, keys: Any) -> None:
    cache = tmp_path / "jwks.json"
    monkeypatch.setenv(cli_hook._JWKS_CACHE_ENV, str(cache))
    cache.write_text(json.dumps({"fetched_at": time.time(), "keys": keys}))
    assert cli_hook._read_jwks_cache() is None
