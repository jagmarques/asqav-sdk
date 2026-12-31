"""Security regressions: redirect refusal, https base, JWKS cache, path ids."""

from __future__ import annotations

import json
import os
import re
import stat
import sys
import urllib.request
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from asqav import _http, cli_hook
from asqav._private_fs import write_private_file
from asqav.client import (
    Agent,
    AsqavConnectionError,
    delete_risk_rule,
    emergency_halt,
    group_sign,
    remove_entity,
    revoke_delegation,
    verify_signature,
)
from asqav.client import _transport, _verify
from asqav.local import LocalQueue
from asqav.verifier.verify_receipt import (
    VerifierInputError,
    _SameHostRedirectHandler,
)
from tests._security_helpers import _Resp, make_agent
from tests.test_publish_runner_isolation import _strings, _triggers, _workflow_files

CI = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"
WORKFLOWS = CI.parent
_BAD_ID = "../x?y=1"
_ENCODED_ID = "..%2Fx%3Fy%3D1"


def _patch_opener(monkeypatch, fake_open) -> None:
    monkeypatch.setattr(_http, "_NO_REDIRECT_OPENER", SimpleNamespace(open=fake_open))


def _start_server(handler: type[BaseHTTPRequestHandler]) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    Thread(target=server.serve_forever, daemon=True).start()
    return server


_ALLOWED_RUNNER_LABELS = frozenset({"ubuntu-latest"})


def _runner_problems(name: str, text: str) -> list[str]:
    doc = yaml.safe_load(text) or {}
    triggers = _triggers(doc)
    if "pull_request" not in triggers and "pull_request_target" not in triggers:
        return []
    out: list[str] = []
    for job_name, job in (doc.get("jobs") or {}).items():
        labels = _strings(job.get("runs-on"))
        if not labels or any(label not in _ALLOWED_RUNNER_LABELS for label in labels):
            out.append(f"{name}:{job_name} runs on {labels!r}")
    return out


def test_pull_request_workflows_run_only_on_github_hosted_runners() -> None:
    problems = {
        f.name: _runner_problems(f.name, f.read_text())
        for f in _workflow_files(WORKFLOWS)
    }
    assert not any(problems.values()), problems


@pytest.mark.parametrize(
    "planted",
    [
        "on: pull_request\njobs:\n  a:\n    runs-on: hz-ci-light\n",
        "on: pull_request\njobs:\n  a:\n    runs-on: [self-hosted, hz-ci-light]\n",
        "on: pull_request\njobs:\n  a:\n    runs-on: ${{ matrix.os }}\n",
        "on: pull_request_target\njobs:\n  a:\n    runs-on: [self-hosted, hz-ci-light]\n",
    ],
    ids=["persistent-label", "self-hosted", "expression", "pr-target"],
)
def test_runner_gate_refuses_each_bypass(planted: str) -> None:
    assert _runner_problems("planted.yml", planted)


@pytest.mark.parametrize(
    "allowed",
    [
        "on: pull_request\njobs:\n  a:\n    runs-on: ubuntu-latest\n",
        "on: pull_request_target\njobs:\n  a:\n    runs-on: ubuntu-latest\n",
        "on: push\njobs:\n  a:\n    runs-on: [self-hosted, hz-ci-light]\n",
    ],
    ids=["pr", "pr-target", "non-pr"],
)
def test_runner_gate_accepts_hosted_labels_and_non_pr_workflows(allowed: str) -> None:
    assert _runner_problems("ok.yml", allowed) == []


def test_runner_gate_scans_yaml_suffix(tmp_path: Path) -> None:
    path = tmp_path / "extra.yaml"
    path.write_text("on: pull_request\njobs:\n  a:\n    runs-on: hz-ci-light\n")
    found = {f.name: _runner_problems(f.name, f.read_text()) for f in _workflow_files(tmp_path)}
    assert found["extra.yaml"]


def test_secure_url_rejects_plaintext_http_and_allows_loopback() -> None:
    with pytest.raises(ValueError, match="https"):
        _http.require_secure_url("http://api.example.test/api/v1")
    _http.require_secure_url("https://api.example.test/api/v1")
    _http.require_secure_url("http://127.0.0.1:8000/api/v1")


def test_transport_refuses_http_base_before_sending_key(monkeypatch) -> None:
    calls: list[str] = []

    def fake_open(request: urllib.request.Request, timeout: float | None = None) -> _Resp:
        calls.append(request.full_url)
        return _Resp()

    _patch_opener(monkeypatch, fake_open)
    monkeypatch.setattr(_transport, "_api_key", "sk_test")
    monkeypatch.setattr(_transport, "_api_base", "http://api.example.test/api/v1")
    with pytest.raises(ValueError, match="https"):
        _transport._urllib_request("GET", "/agents")
    assert calls == []


def test_transport_refuses_cross_origin_final_url(monkeypatch) -> None:
    def fake_open(request: urllib.request.Request, timeout: float | None = None) -> _Resp:
        return _Resp(b"{}", final_url="https://other.example/api/v1/agents")

    _patch_opener(monkeypatch, fake_open)
    monkeypatch.setattr(_transport, "_api_key", "sk_test")
    monkeypatch.setattr(_transport, "_api_base", "https://api.example.test/api/v1")
    with pytest.raises(AsqavConnectionError, match="refusing redirect"):
        _transport._urllib_request("GET", "/agents")


def test_transport_allows_same_origin_https_response(monkeypatch) -> None:
    def fake_open(request: urllib.request.Request, timeout: float | None = None) -> _Resp:
        return _Resp(b'{"ok": true}', final_url="https://api.example.test/api/v1/agents")

    _patch_opener(monkeypatch, fake_open)
    monkeypatch.setattr(_transport, "_api_key", "sk_test")
    monkeypatch.setattr(_transport, "_api_base", "https://api.example.test/api/v1")
    assert _transport._urllib_request("GET", "/agents") == {"ok": True}


def test_open_no_redirect_refuses_loopback_302_without_second_request() -> None:
    hits: list[str] = []

    class Target(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            hits.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, *_args: object) -> None:
            pass

    target = _start_server(Target)
    target_url = f"http://127.0.0.1:{target.server_address[1]}/steal"

    class Source(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(302)
            self.send_header("Location", target_url)
            self.end_headers()

        def log_message(self, *_args: object) -> None:
            pass

    source = _start_server(Source)
    try:
        request = urllib.request.Request(
            f"http://127.0.0.1:{source.server_address[1]}/agent",
            headers={"X-API-Key": "sk_test"},
        )
        with pytest.raises(_http.RedirectRefused):
            _http.open_no_redirect(request, timeout=5)
        assert hits == []
    finally:
        source.shutdown()
        source.server_close()
        target.shutdown()
        target.server_close()


@pytest.mark.parametrize(
    ("name", "verb", "invoke"),
    [
        ("countersign", "_post", lambda a: a.countersign(_BAD_ID)),
        ("revoke", "_post", lambda a: replace(a, agent_id=_BAD_ID).revoke()),
        ("delete_risk_rule", "_delete", lambda a: delete_risk_rule(_BAD_ID)),
        ("revoke_delegation", "_delete", lambda a: revoke_delegation(_BAD_ID)),
        ("remove_entity", "_delete", lambda a: remove_entity(_BAD_ID)),
        ("group_sign", "_post", lambda a: group_sign(_BAD_ID, "deadbeef")),
        ("emergency_halt", "_post", lambda a: emergency_halt(_BAD_ID)),
    ],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_client_path_identifiers_are_percent_encoded(monkeypatch, name, verb, invoke) -> None:
    captured: list[str] = []

    def fake(path: str, *args: Any, **kwargs: Any) -> dict[str, Any]:
        captured.append(path)
        raise RuntimeError("stop")

    monkeypatch.setattr(_transport, verb, fake)
    with pytest.raises(RuntimeError):
        invoke(make_agent())
    assert len(captured) == 1, name
    assert _ENCODED_ID in captured[0]
    assert "../" not in captured[0]


def test_verify_signature_encodes_path_identifier(monkeypatch) -> None:
    urls: list[str] = []

    def fake_fetch(url: str) -> dict[str, Any]:
        urls.append(url)
        raise RuntimeError("stop")

    monkeypatch.setattr(_transport, "_api_base", "https://api.example.test/api/v1")
    monkeypatch.setattr(_verify, "_fetch_verification", fake_fetch)
    with pytest.raises(RuntimeError):
        verify_signature(_BAD_ID)
    assert urls == [f"https://api.example.test/api/v1/verify/{_ENCODED_ID}"]


def test_jwks_fetch_rejects_http_base(monkeypatch) -> None:
    monkeypatch.setattr(_transport, "_api_base", "http://api.example.test/api/v1")
    called: list[str] = []

    def fake_open(request: urllib.request.Request, timeout: float | None = None) -> _Resp:
        called.append(request.full_url)
        return _Resp()

    _patch_opener(monkeypatch, fake_open)
    with pytest.raises(ValueError, match="https"):
        cli_hook._fetch_jwks(1.0)
    assert called == []


def test_jwks_fetch_refuses_redirect_final_url(monkeypatch) -> None:
    monkeypatch.setattr(_transport, "_api_base", "https://api.example.test/api/v1")

    def fake_open(request: urllib.request.Request, timeout: float | None = None) -> _Resp:
        return _Resp(final_url="http://api.example.test/.well-known/jwks.json")

    _patch_opener(monkeypatch, fake_open)
    with pytest.raises(_http.RedirectRefused):
        cli_hook._fetch_jwks(1.0)


def test_jwks_fetch_rejects_non_object_keys(monkeypatch) -> None:
    monkeypatch.setattr(_transport, "_api_base", "https://api.example.test/api/v1")

    def fake_open(request: urllib.request.Request, timeout: float | None = None) -> _Resp:
        return _Resp(json.dumps({"keys": "not-a-list"}).encode(), request.full_url)

    _patch_opener(monkeypatch, fake_open)
    with pytest.raises(ValueError, match="keys"):
        cli_hook._fetch_jwks(1.0)


def test_jwks_cache_rejects_invalid_payload_without_replacing(monkeypatch, tmp_path) -> None:
    cache = tmp_path / "jwks.json"
    monkeypatch.setenv(cli_hook._JWKS_CACHE_ENV, str(cache))
    cli_hook._write_jwks_cache({"keys": [{"kid": "k-live"}]})
    before = cache.read_text()
    with pytest.raises(ValueError, match="keys"):
        cli_hook._write_jwks_cache({"keys": "bad"})
    assert cache.read_text() == before


@pytest.mark.parametrize(
    "newurl",
    [
        "http://issuer.example/.well-known/jwks.json",
        "https://other.example/.well-known/jwks.json",
        "https://issuer.example:444/.well-known/jwks.json",
    ],
)
def test_verifier_redirect_refuses_downgrade_port_or_host(newurl: str) -> None:
    handler = _SameHostRedirectHandler()
    req = urllib.request.Request("https://issuer.example/.well-known/jwks.json")
    with pytest.raises(VerifierInputError, match="redirect"):
        handler.redirect_request(req, None, 302, "Found", {}, newurl)


_NPM_GLOBAL_INSTALL = re.compile(r"\bnpm\s+install\s+-g\s+(\S+)")
_NPM_EXACT_VERSION = re.compile(r"npm@\d+\.\d+\.\d+")


def _npm_specs(text: str) -> list[str]:
    return _NPM_GLOBAL_INSTALL.findall(text)


def _is_exact_npm_version(spec: str) -> bool:
    return bool(_NPM_EXACT_VERSION.fullmatch(spec))


def test_publish_npm_install_is_exact_version() -> None:
    specs = _npm_specs((WORKFLOWS / "publish.yml").read_text())
    assert specs, "publish.yml installs no npm version"
    assert all(_is_exact_npm_version(spec) for spec in specs), specs


@pytest.mark.parametrize("planted", ["npm@latest", "npm@^11.5.1", "npm@~11.2", "npm"])
def test_npm_spec_check_refuses_loose_specs(planted: str) -> None:
    assert not _is_exact_npm_version(planted)


def test_npm_spec_check_accepts_exact_version() -> None:
    assert _is_exact_npm_version("npm@11.5.1")


def test_private_file_creation_is_exclusive_0600(tmp_path: Path) -> None:
    target = tmp_path / "key.pem"
    write_private_file(target, b"secret")
    assert stat.S_IMODE(os.stat(target).st_mode) == 0o600
    assert target.read_bytes() == b"secret"
    with pytest.raises(FileExistsError):
        write_private_file(target, b"overwrite")
    assert target.read_bytes() == b"secret"


def test_private_file_write_removes_partial_file_on_failure(monkeypatch, tmp_path: Path) -> None:
    target = tmp_path / "key.pem"

    def fail_fchmod(fd: int, mode: int) -> None:
        raise OSError("operation not permitted")

    with monkeypatch.context() as m:
        m.setattr(os, "fchmod", fail_fchmod)
        with pytest.raises(OSError):
            write_private_file(target, b"secret")
    assert not target.exists()
    write_private_file(target, b"secret")
    assert target.read_bytes() == b"secret"


def test_private_file_write_on_windows_without_fchmod(monkeypatch, tmp_path: Path) -> None:
    target = tmp_path / "win.pem"
    # Restore os.name before the call report renders its path, or pytest crashes
    with monkeypatch.context() as m:
        m.setattr(os, "name", "nt")
        m.delattr(os, "fchmod", raising=False)
        write_private_file(target, b"secret")
    assert target.read_bytes() == b"secret"


def test_enqueue_under_permissive_umask_still_creates_0600_item(tmp_path: Path) -> None:
    if sys.platform == "win32":
        pytest.skip("POSIX modes")
    old = os.umask(0o777)
    try:
        queue = LocalQueue(queue_dir=str(tmp_path / "q"))
        item_id = queue.enqueue("agent_abc", "api:call", {"private": "context"})
    finally:
        os.umask(old)
    item = tmp_path / "q" / f"{item_id}.json"
    assert stat.S_IMODE(os.stat(item).st_mode) == 0o600


def test_queue_dir_chmod_failure_refused_only_when_mode_not_0700(monkeypatch, tmp_path: Path) -> None:
    def fail_chmod(path: Any, mode: int, *args: Any, **kwargs: Any) -> None:
        raise PermissionError("operation not permitted")

    bad = tmp_path / "loose"
    bad.mkdir()
    os.chmod(bad, 0o755)
    with monkeypatch.context() as m:
        m.setattr(os, "chmod", fail_chmod)
        with pytest.raises(PermissionError, match="ASQAV_QUEUE_DIR"):
            LocalQueue(queue_dir=str(bad))
    good = tmp_path / "strict"
    good.mkdir()
    os.chmod(good, 0o700)
    with monkeypatch.context() as m:
        m.setattr(os, "chmod", fail_chmod)
        queue = LocalQueue(queue_dir=str(good))
    assert queue.queue_dir == good
