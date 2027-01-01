"""A CLI call sends its key over https, or http to loopback, to one route."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import pytest
from click.testing import Result
from typer.testing import CliRunner

from asqav.cli import app
from asqav.client import _transport
from tests._security_helpers import (
    BAD_ID,
    ENCODED_ID,
    HTTP_BASE,
    HTTPS_BASE,
    Resp,
    isolate_transport,
    patch_opener,
    redirecting_server,
)

OUT = "{out}"

#: One command for each place where the CLI builds its own request
OWN_REQUESTS = {
    "session token": ["org", "halt", "org_1", "--yes"],
    "maintenance key": ["migrate", "run", "v3-22"],
    "report download": ["compliance", "download", "rep_1", "-o", OUT],
    "doctor": ["doctor"],
}


@pytest.fixture(autouse=True)
def _credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    isolate_transport(monkeypatch)
    monkeypatch.setattr(_transport, "_HTTPX_AVAILABLE", False)
    monkeypatch.setenv("ASQAV_API_KEY", "sk_test")
    monkeypatch.setenv("ASQAV_SESSION_TOKEN", "jwt_admin")
    monkeypatch.setenv("ASQAV_MAINTENANCE_KEY", "mk_test")


def _echo(request: urllib.request.Request) -> Resp:
    return Resp(final_url=request.full_url)


def _record_keys(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str | None]]:
    """Answer every request and return each URL with the API key it carried."""
    seen: list[tuple[str, str | None]] = []

    def answer(request: urllib.request.Request) -> Resp:
        seen.append((request.full_url, request.get_header("X-api-key")))
        return _echo(request)

    patch_opener(monkeypatch, answer)
    return seen


def _run(argv: list[str], folder: Path, base: str) -> Result:
    words = [str(folder / "report.pdf") if word == OUT else word for word in argv]
    return CliRunner().invoke(app, words, env={"ASQAV_API_URL": base})


@pytest.mark.parametrize("argv", OWN_REQUESTS.values(), ids=OWN_REQUESTS)
def test_a_redirect_target_never_sees_the_credential(tmp_path: Path, argv: list[str]) -> None:
    with redirecting_server() as (base, stolen):
        result = _run(argv, tmp_path, base)
    assert stolen == []
    assert result.exit_code == 1
    assert "refusing redirect" in result.output
    assert list(tmp_path.glob("report.pdf")) == []


@pytest.mark.parametrize(
    "argv",
    [*OWN_REQUESTS.values(), ["sessions", "end", "sess_1"]],
    ids=[*OWN_REQUESTS, "sdk call"],
)
def test_plain_http_is_refused_before_anything_is_sent(
    monkeypatch, tmp_path: Path, argv: list[str]
) -> None:
    opened = patch_opener(monkeypatch, _echo)
    result = _run(argv, tmp_path, HTTP_BASE)
    assert opened == []
    assert result.exit_code == 1
    assert "https is required" in result.output


def test_isolation_drops_the_base_of_an_earlier_init(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(_transport, "_explicit_api_base", "https://earlier.example.test/api/v1")
    isolate_transport(monkeypatch)
    opened = patch_opener(monkeypatch, _echo)
    _run(["sessions", "end", "sess_1"], tmp_path, HTTP_BASE)
    assert opened == []
    _run(["sessions", "end", "sess_1"], tmp_path, HTTPS_BASE)
    assert opened == [f"{HTTPS_BASE}/sessions/sess_1"]


def test_doctor_sends_the_key_only_to_the_base_it_names(monkeypatch, tmp_path: Path) -> None:
    earlier = "https://earlier.example.test/api/v1"
    monkeypatch.setattr(_transport, "_explicit_api_base", earlier)
    seen = _record_keys(monkeypatch)
    _run(["doctor"], tmp_path, HTTP_BASE)
    assert seen == []
    _run(["doctor"], tmp_path, HTTPS_BASE)
    assert (f"{HTTPS_BASE}/agents", "sk_test") in seen
    assert (f"{HTTPS_BASE}/health", None) in seen
    assert [url for url, _ in seen if not url.startswith(HTTPS_BASE)] == []


@pytest.mark.parametrize("key", ["sk_test", ""], ids=["with key", "without key"])
def test_doctor_probes_the_configured_base_and_ends_its_list(
    monkeypatch, tmp_path: Path, key: str
) -> None:
    monkeypatch.setenv("ASQAV_API_KEY", key)
    seen = _record_keys(monkeypatch)
    result = _run(["doctor"], tmp_path, HTTP_BASE)
    assert seen == []
    assert result.exit_code == 1
    assert "API edge probe refused" in result.output
    assert "SDK version" in result.output
    assert "All checks passed" not in result.output
    _run(["doctor"], tmp_path, HTTPS_BASE)
    health = f"{HTTPS_BASE}/health"
    authenticated = [(health, key)] if key else []
    assert [sent for sent in seen if sent[0] == health] == [*authenticated, (health, None)]


@pytest.mark.parametrize(
    ("argv", "route"),
    [
        (["sessions", "end", BAD_ID], "/sessions/{}"),
        (["policies", "delete", BAD_ID], "/policies/{}"),
        (["webhooks", "delete", BAD_ID], "/alerts/webhooks/{}"),
        (["payloads", "erase", BAD_ID, "--yes"], "/signatures/payloads/{}"),
        (["org", "set-compliance-strict", BAD_ID, "--enable"], "/orgs/{}"),
        (["org", "halt", BAD_ID, "--yes"], "/orgs/{}/emergency-halt"),
        (["org", "resume", BAD_ID], "/orgs/{}/emergency-halt/deactivate"),
        (["keys", "revoke", BAD_ID, "--yes"], "/keys/{}"),
        (["compliance", "download", BAD_ID, "-o", OUT], "/compliance-reports/{}/download"),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_an_id_stays_one_path_segment(
    monkeypatch, tmp_path: Path, argv: list[str], route: str
) -> None:
    opened = patch_opener(monkeypatch, _echo)
    result = _run(argv, tmp_path, HTTPS_BASE)
    assert opened == [HTTPS_BASE + route.format(ENCODED_ID)]
    assert result.exit_code == 0, result.output


@pytest.mark.parametrize(
    "argv", [["org", "halt", "..", "--yes"], ["sessions", "end", ".."]], ids=["own", "sdk"]
)
def test_a_dot_segment_is_refused_without_a_request(
    monkeypatch, tmp_path: Path, argv: list[str]
) -> None:
    opened = patch_opener(monkeypatch, _echo)
    result = _run(argv, tmp_path, HTTPS_BASE)
    assert opened == []
    assert result.exit_code == 1
    assert "refusing path identifier" in result.output


@pytest.mark.parametrize(
    ("digest", "accepted"),
    [
        ("A" * 64, True),
        ("sha256:" + "a" * 64, True),
        ("sha256:" + "a" * 64 + "\n", False),
        ("sha256:" + "a" * 63, False),
        ("sha256:x/../../agents", False),
        ("sha256:a?b", False),
    ],
    ids=["bare", "prefixed", "newline", "short", "route", "query"],
)
def test_only_a_sha256_digest_reaches_the_policy_route(
    monkeypatch, tmp_path: Path, digest: str, accepted: bool
) -> None:
    opened = patch_opener(monkeypatch, _echo)
    result = _run(["audit-pack", "policy", digest], tmp_path, HTTPS_BASE)
    wanted = [f"{HTTPS_BASE}/audit-pack/policy/sha256:{'a' * 64}"] if accepted else []
    assert opened == wanted
    assert result.exit_code == (0 if accepted else 1)
    assert accepted or "sha256:<64-hex>" in result.output
