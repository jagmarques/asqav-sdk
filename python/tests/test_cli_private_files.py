"""The CLI keeps an existing key file and refuses a queue others can open."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from asqav.cli import app
from asqav.client import _transport
from tests._security_helpers import isolate_transport, posix_only


@posix_only
def test_keys_generate_writes_an_owner_only_file(tmp_path: Path) -> None:
    target = tmp_path / "key.pem"
    result = CliRunner().invoke(app, ["keys", "generate", "--out", str(target)])
    assert result.exit_code == 0, result.output
    assert f"Private key written to {target} (mode 0600)." in result.output
    assert stat.S_IMODE(target.stat().st_mode) == 0o600


@posix_only
def test_keys_generate_keeps_no_file_whose_mode_cannot_be_set(
    monkeypatch, tmp_path: Path
) -> None:
    def refuse(_fd: int, _mode: int) -> None:
        raise PermissionError("operation not permitted")

    target = tmp_path / "key.pem"
    with monkeypatch.context() as patch:
        patch.setattr(os, "fchmod", refuse)
        result = CliRunner().invoke(app, ["keys", "generate", "--out", str(target)])
    assert result.exit_code == 1
    assert "Error writing key file" in result.output
    assert "Private key written" not in result.output
    assert not target.exists()


def test_keys_generate_never_overwrites_a_file(tmp_path: Path) -> None:
    target = tmp_path / "key.pem"
    target.write_bytes(b"the key in use")
    result = CliRunner().invoke(app, ["keys", "generate", "--out", str(target)])
    assert target.read_bytes() == b"the key in use"
    assert result.exit_code == 1
    assert "Error writing key file" in result.output
    assert "Private key written" not in result.output


@posix_only
@pytest.mark.parametrize(
    "argv",
    [["queue", "count"], ["queue", "list"], ["queue", "clear", "--yes"], ["sync"]],
    ids=" ".join,
)
def test_a_queue_others_can_open_ends_the_command(
    monkeypatch, tmp_path: Path, argv: list[str]
) -> None:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise PermissionError("operation not permitted")

    isolate_transport(monkeypatch)
    monkeypatch.setattr(_transport, "_HTTPX_AVAILABLE", False)
    folder = tmp_path / "queue"
    folder.mkdir()
    folder.chmod(0o755)
    env = {"ASQAV_API_KEY": "sk_test", "ASQAV_QUEUE_DIR": str(folder)}
    with monkeypatch.context() as patch:
        patch.setattr(os, "chmod", refuse)
        result = CliRunner().invoke(app, argv, env=env)
    assert result.exit_code == 1, result.output
    assert f"Error: refusing queue dir {folder}: mode is 0755" in result.output


@pytest.mark.parametrize(
    "argv",
    [["queue", "count"], ["queue", "list"], ["queue", "clear", "--yes"], ["sync"]],
    ids=" ".join,
)
@pytest.mark.parametrize("parts", [("sub", "..", "queue"), ("a-file",)], ids=["dots", "file"])
def test_an_unusable_queue_path_ends_in_one_line(
    monkeypatch, tmp_path: Path, argv: list[str], parts: tuple[str, ...]
) -> None:
    isolate_transport(monkeypatch)
    monkeypatch.setattr(_transport, "_HTTPX_AVAILABLE", False)
    (tmp_path / "a-file").write_text("not a folder")
    env = {"ASQAV_API_KEY": "sk_test", "ASQAV_QUEUE_DIR": str(tmp_path.joinpath(*parts))}
    result = CliRunner().invoke(app, argv, env=env)
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert result.exit_code == 1
    assert result.output.startswith("Error: "), result.output
    assert result.output.count("\n") == 1, result.output
