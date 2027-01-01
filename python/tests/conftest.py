"""Test-suite isolation for the file-backed credential layer.

Points ASQAV_CREDENTIALS_PATH at a per-test nonexistent path so no test reads a
real ~/.asqav/credentials file, which would otherwise flip the "no key" paths.
Clears ASQAV_LOCAL_KEY_PATH so no test uses a key at an inherited path.
"""

from __future__ import annotations

import pytest

from asqav import pytest_plugin


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    # A plugin left on signs this test against the real API after its body
    before = pytest_plugin._get_state_for_tests().enabled
    try:
        return (yield)
    finally:
        left_on = pytest_plugin._get_state_for_tests().enabled and not before
        if left_on:
            pytest_plugin._reset_state_for_tests()
        assert not left_on, "the test left the asqav pytest plugin enabled"


@pytest.fixture(autouse=True)
def _isolate_asqav_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv("ASQAV_CREDENTIALS_PATH", str(tmp_path / "credentials"))
    monkeypatch.delenv("ASQAV_LOCAL_KEY_PATH", raising=False)


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.delenv("ASQAV_CREDENTIALS_PATH", raising=False)
    monkeypatch.delenv("ASQAV_API_KEY", raising=False)
    monkeypatch.delenv("ASQAV_API_BASE", raising=False)
    monkeypatch.delenv("ASQAV_API_URL", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


@pytest.fixture
def signing_transport():
    from asqav.client import _transport

    saved = (_transport._mode, _transport._org_salt, _transport._api_key)
    _transport._api_key = "sk_test"
    yield
    _transport._mode, _transport._org_salt, _transport._api_key = saved
