"""Each CLI call sends its key to the base in force for that call."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

import asqav
from asqav import cli_hook
from asqav.cli import app
from asqav.client import _transport
from tests._security_helpers import (
    HTTP_BASE,
    HTTPS_BASE,
    Resp,
    isolate_transport,
    patch_opener,
)

EARLIER = "https://earlier.example.test/api/v1"


@pytest.fixture(autouse=True)
def _transport_state(monkeypatch: pytest.MonkeyPatch) -> None:
    isolate_transport(monkeypatch)
    monkeypatch.setattr(_transport, "_HTTPX_AVAILABLE", False)


def test_a_key_never_goes_to_the_base_doctor_used_before(monkeypatch) -> None:
    sent: list[tuple[str, str | None]] = []

    def answer(request) -> Resp:
        sent.append((request.full_url, request.get_header("X-api-key")))
        return Resp(b'{"agents": []}')

    patch_opener(monkeypatch, answer)
    runner = CliRunner()
    runner.invoke(app, ["doctor"], env={"ASQAV_API_KEY": "sk_one", "ASQAV_API_URL": EARLIER})
    assert (f"{EARLIER}/agents", "sk_one") in sent
    sent.clear()
    env = {"ASQAV_API_KEY": "sk_two", "ASQAV_API_URL": HTTPS_BASE}
    result = runner.invoke(app, ["agents", "list"], env=env)
    assert result.exit_code == 0, result.output
    assert sent == [(f"{HTTPS_BASE}/agents", "sk_two")]


def test_a_hook_signs_at_the_base_of_its_own_call(monkeypatch) -> None:
    asqav.init(api_key="sk_one", base_url=EARLIER)
    monkeypatch.setenv("ASQAV_API_URL", HTTPS_BASE)
    opened = patch_opener(monkeypatch, lambda request: Resp())
    with pytest.raises(asqav.AsqavError):
        cli_hook._sign_event(
            action_type="t", context={}, session_id="", compliance_fields={},
            api_key="sk_two", agent_id="agt_1",
        )
    assert opened == [f"{HTTPS_BASE}/agents/agt_1"]


def test_code_authorship_sends_its_key_to_the_base_of_its_own_call(monkeypatch) -> None:
    asqav.init(api_key="sk_one", base_url=EARLIER)
    opened = patch_opener(monkeypatch, lambda request: Resp())
    words = ["hook", "code-authorship", "--repo", "o/r", "--commit-sha", "a" * 40]
    env = {"ASQAV_API_KEY": "sk_two", "ASQAV_API_URL": HTTPS_BASE}
    result = CliRunner().invoke(app, words, env=env)
    assert opened == [f"{HTTPS_BASE}/code-authorship"]
    assert result.exit_code == 0, result.output


def test_init_demo_sends_its_key_to_the_base_of_its_own_call(monkeypatch) -> None:
    asqav.init(api_key="sk_one", base_url=EARLIER)
    opened = patch_opener(monkeypatch, lambda request: Resp())
    env = {"ASQAV_API_KEY": "sk_two", "ASQAV_API_URL": HTTPS_BASE}
    CliRunner().invoke(app, ["init", "--demo"], env=env)
    assert opened, "the demo sent nothing"
    assert all(url.startswith(f"{HTTPS_BASE}/") for url in opened), opened


def test_code_authorship_reports_a_refused_base_in_one_line(monkeypatch) -> None:
    opened = patch_opener(monkeypatch, lambda request: Resp())
    words = ["hook", "code-authorship", "--repo", "o/r", "--commit-sha", "a" * 40]
    env = {"ASQAV_API_KEY": "sk_two", "ASQAV_API_URL": HTTP_BASE}
    result = CliRunner().invoke(app, words, env=env)
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert result.exit_code == 1
    assert "code-authorship recording failed" in result.output
    assert opened == []
