"""Unit tests for the code-authorship recording action.

No network, no real Asqav API: asqav.client._transport._post is mocked.
These tests cover the load-bearing pieces of the action:

1. advisory change_digest computation (wire form + diff hashing),
2. the action posts the ADVISORY digest to POST /v1/code-authorship,
3. the written in-toto Statement binds the SERVER subject digest (not the
   advisory one), and digest_match reports advisory-vs-server agreement.
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ACTION_DIR = Path(__file__).resolve().parent
SDK_SRC = ACTION_DIR.parent / "python" / "src"
sys.path.insert(0, str(ACTION_DIR))
sys.path.insert(0, str(SDK_SRC))

# A globally installed `asqav` (or an editable install pointing at another
# checkout) can shadow the in-repo SDK. Purge any cached import so the module
# under test resolves to this worktree's python/src.
for _name in [m for m in list(sys.modules) if m == "asqav" or m.startswith("asqav.")]:
    del sys.modules[_name]

import sign_code_authorship as mod  # noqa: E402

from asqav.code_authorship import CODE_AUTHORSHIP_PATH  # noqa: E402

SERVER_HEX = "f" * 64
ADVISORY_HEX = "1" * 64


# --- advisory change_digest computation --------------------------------------


def test_change_digest_hashes_supplied_diff_text():
    diff = "diff --git a/x b/x\n+hello\n"
    expected = "sha256:" + hashlib.sha256(diff.encode("utf-8")).hexdigest()
    assert mod.compute_change_digest("base", "head", diff_text=diff) == expected


def test_change_digest_is_sha256_wire_form():
    digest = mod.compute_change_digest("base", "head", diff_text="anything")
    assert digest.startswith("sha256:")
    hex_part = digest.split(":", 1)[1]
    assert len(hex_part) == 64
    assert all(c in "0123456789abcdef" for c in hex_part)


def test_change_digest_falls_back_to_head_sha_without_base():
    head = "a" * 40
    expected = "sha256:" + hashlib.sha256(head.encode("utf-8")).hexdigest()
    assert mod.compute_change_digest(None, head, diff_text=None) == expected


# --- server response builders -------------------------------------------------


def _server_envelope(*, server_hex: str, digest_match: bool, advisory: str) -> dict:
    return {
        "_type": "https://in-toto.io/Statement/v1",
        "subject": [
            {"name": "owner/repo@" + "c" * 40, "digest": {"sha256": server_hex}}
        ],
        "predicateType": "https://asqav.com/attestation/code-authorship/v1",
        "predicate": {
            "base_sha": "b" * 40,
            "capture_layer": "github_sha_pull",
            "asset_class": "code",
            "advisory_client_digest": advisory,
            "digest_match": digest_match,
        },
    }


def _server_response(*, server_hex: str, digest_match: bool, advisory: str) -> dict:
    return {
        "envelope": _server_envelope(
            server_hex=server_hex, digest_match=digest_match, advisory=advisory
        ),
        "receipt": {"signature_id": "sig_ca", "algorithm": "ML-DSA-65"},
        "kid": "key_ca",
        "jwks_url": "https://api.asqav.com/.well-known/jwks.json",
        "server_digest": "sha256:" + server_hex,
        "digest_match": digest_match,
    }


# --- end-to-end with a mocked server -----------------------------------------


def test_sign_and_export_posts_advisory_and_binds_server_subject(monkeypatch, tmp_path):
    captured: dict = {}
    advisory = "sha256:" + ADVISORY_HEX

    def fake_post(path: str, body: dict) -> dict:
        captured["path"] = path
        captured["body"] = body
        # The server recomputes a DIFFERENT digest than the advisory one.
        return _server_response(
            server_hex=SERVER_HEX, digest_match=False, advisory=advisory
        )

    monkeypatch.setattr("asqav.client._transport._post", fake_post)

    ctx = mod.GitContext(
        repo_ref="owner/repo",
        commit_sha="c" * 40,
        base_sha="b" * 40,
        change_digest=advisory,
    )
    intoto_path = tmp_path / "out.intoto.jsonl"

    outputs = mod.sign_and_export(
        api_key="sk_test",
        change_class="write",
        author="model:claude-opus-4-8",
        intoto_path=str(intoto_path),
        git_ctx=ctx,
    )

    # The action posts to /v1/code-authorship with the ADVISORY digest.
    assert captured["path"] == CODE_AUTHORSHIP_PATH
    body = captured["body"]
    assert body["repo"] == "owner/repo"
    assert body["commit_sha"] == "c" * 40
    assert body["base_sha"] == "b" * 40
    assert body["change_digest"] == advisory
    assert body["change_class"] == "write"
    assert body["author"] == "model:claude-opus-4-8"
    # The server reads anchor as a boolean and refuses any reference string
    assert "anchor" not in body

    # The written Statement binds the SERVER subject digest, not the advisory one.
    stmt = json.loads(intoto_path.read_text())
    assert stmt["_type"] == "https://in-toto.io/Statement/v1"
    assert stmt["predicateType"] == "https://asqav.com/attestation/code-authorship/v1"
    assert stmt["subject"][0]["digest"]["sha256"] == SERVER_HEX
    assert stmt["subject"][0]["digest"]["sha256"] != ADVISORY_HEX
    assert stmt["predicate"]["capture_layer"] == "github_sha_pull"
    assert stmt["predicate"]["advisory_client_digest"] == advisory

    # digest_match reports the advisory-vs-server disagreement.
    assert outputs["digest-match"] == "false"
    assert outputs["server-digest"] == "sha256:" + SERVER_HEX
    assert outputs["capture-layer"] == "github_sha_pull"
    assert outputs["signature-id"] == "sig_ca"
    assert outputs["intoto-statement-path"] == str(intoto_path)


def test_sign_and_export_reports_digest_match_true(monkeypatch, tmp_path):
    advisory = "sha256:" + ADVISORY_HEX

    def fake_post(path: str, body: dict) -> dict:
        # Server recomputation agrees with the advisory digest.
        return _server_response(
            server_hex=ADVISORY_HEX, digest_match=True, advisory=advisory
        )

    monkeypatch.setattr("asqav.client._transport._post", fake_post)

    ctx = mod.GitContext(
        repo_ref="owner/repo",
        commit_sha="c" * 40,
        base_sha="b" * 40,
        change_digest=advisory,
    )
    intoto_path = tmp_path / "out.intoto.jsonl"

    outputs = mod.sign_and_export(
        api_key="sk_test",
        change_class="write",
        author=None,
        intoto_path=str(intoto_path),
        git_ctx=ctx,
    )

    assert outputs["digest-match"] == "true"
    assert outputs["server-digest"] == "sha256:" + ADVISORY_HEX
    stmt = json.loads(intoto_path.read_text())
    assert stmt["subject"][0]["digest"]["sha256"] == ADVISORY_HEX
    assert stmt["predicate"]["digest_match"] is True


# --- git context and inputs ---------------------------------------------------


def _capture_request(monkeypatch, tmp_path) -> dict:
    """Let main() run up to the POST and return the body it would send."""
    sent: dict = {}

    def fake_post(path: str, body: dict) -> dict:
        sent.update(body)
        return _server_response(
            server_hex=SERVER_HEX, digest_match=False, advisory=body["change_digest"]
        )

    monkeypatch.setattr("asqav.client._transport._post", fake_post)
    monkeypatch.setenv("ASQAV_API_KEY", "sk_test")
    monkeypatch.setenv("ASQAV_INTOTO_PATH", str(tmp_path / "out.intoto.jsonl"))
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    return sent


def _git(cwd: Path, *args: str) -> str:
    done = subprocess.run(
        ["git", *args], cwd=cwd, check=True, capture_output=True, text=True
    )
    return done.stdout.strip()


def _commit(repo: Path, name: str) -> str:
    (repo / name).write_text(name + "\n")
    _git(repo, "add", name)
    _git(repo, "commit", "-m", name)
    return _git(repo, "rev-parse", "HEAD")


@pytest.fixture
def pushed(monkeypatch, tmp_path):
    """A bare origin and a clone that pushed a base commit and an old tip."""
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for role in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{role}_NAME", "t")
        monkeypatch.setenv(f"GIT_{role}_EMAIL", "t@example.com")
    origin, work = tmp_path / "origin.git", tmp_path / "work"
    _git(tmp_path, "init", "--bare", "-b", "main", str(origin))
    _git(origin, "config", "uploadpack.allowAnySHA1InWant", "true")
    _git(tmp_path, "clone", origin.as_uri(), str(work))
    base = _commit(work, "base")
    before = _commit(work, "old")
    _git(work, "push", "origin", "HEAD:main")
    return origin, work, base, before


def _run_push(monkeypatch, tmp_path, origin: Path, before: str, head: str):
    """Run the action in a fresh checkout of origin for the push before..head."""
    runner = tmp_path / "runner"
    _git(tmp_path, "clone", origin.as_uri(), str(runner))
    event_path = tmp_path / "event.json"
    event_path.write_text(json.dumps({"before": before}))
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event_path))
    monkeypatch.setenv("GITHUB_SHA", head)
    monkeypatch.chdir(runner)
    sent = _capture_request(monkeypatch, tmp_path)
    return mod.main(), sent, runner


def test_force_push_records_the_diff_from_the_common_ancestor(
    monkeypatch, tmp_path, pushed
):
    origin, work, base, before = pushed
    _git(work, "reset", "--hard", base)
    head = _commit(work, "new")
    _git(work, "push", "--force", "origin", "HEAD:main")

    code, sent, runner = _run_push(monkeypatch, tmp_path, origin, before, head)

    assert code == 0
    # The server accepts only an ancestor of head, which the old tip is not
    assert sent["base_sha"] == base
    diff = subprocess.run(
        ["git", "diff", f"{base}..{head}"], cwd=runner, check=True, capture_output=True
    ).stdout
    assert sent["change_digest"] == "sha256:" + hashlib.sha256(diff).hexdigest()


@pytest.mark.parametrize("rewrite", ["rewind", "unrelated"])
def test_push_without_a_usable_ancestor_sends_no_base(
    monkeypatch, tmp_path, pushed, rewrite
):
    origin, work, base, before = pushed
    if rewrite == "rewind":
        _git(work, "reset", "--hard", base)
        head = base
    else:
        _git(work, "checkout", "--orphan", "fresh")
        head = _commit(work, "new")
    _git(work, "push", "--force", "origin", "HEAD:main")

    code, sent, _ = _run_push(monkeypatch, tmp_path, origin, before, head)

    assert code == 0
    assert "base_sha" not in sent


@pytest.mark.parametrize(
    ("event", "base_sha"),
    [
        ({"before": "a" * 40}, "a" * 40),
        ({"before": "0" * 40}, None),
        ({"pull_request": {"base": {"sha": "b" * 40}}, "before": "a" * 40}, "b" * 40),
    ],
)
def test_git_context_takes_the_base_from_the_event(monkeypatch, tmp_path, event, base_sha):
    event_path = tmp_path / "event.json"
    event_path.write_text(json.dumps(event))
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event_path))
    monkeypatch.setattr(mod, "compute_change_digest", lambda *_: "sha256:" + ADVISORY_HEX)
    # The git side of a push has its own tests on a real repository
    monkeypatch.setattr(mod, "_push_base", lambda before, _head: before)

    assert mod._read_git_context().base_sha == base_sha


@pytest.mark.parametrize(("value", "anchored"), [("", False), ("false", False), ("true", True)])
def test_anchor_input_reaches_the_request_as_a_boolean(
    monkeypatch, tmp_path, value, anchored
):
    ctx = mod.GitContext("owner/repo", "c" * 40, "b" * 40, "sha256:" + ADVISORY_HEX)
    monkeypatch.setattr(mod, "_read_git_context", lambda: ctx)
    monkeypatch.setenv("ASQAV_ANCHOR", value)
    sent = _capture_request(monkeypatch, tmp_path)

    assert mod.main() == 0
    if anchored:
        assert sent.get("anchor") is True
    else:
        assert "anchor" not in sent


def test_anchor_input_that_is_not_a_boolean_is_refused(monkeypatch):
    calls: list = []
    monkeypatch.setenv("ASQAV_API_KEY", "sk_test")
    monkeypatch.setenv("ASQAV_ANCHOR", "https://github.com/owner/repo/pull/7")
    monkeypatch.setattr(mod, "sign_and_export", lambda **kwargs: calls.append(kwargs))

    assert mod.main() == 2
    assert calls == []


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
