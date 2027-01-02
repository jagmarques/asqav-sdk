"""write_private_file leaves an owner-only file or none."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from cryptography.hazmat.primitives.serialization import load_pem_private_key
from typer.testing import CliRunner

from asqav import _private_fs
from asqav._private_fs import write_private_file
from asqav.cli import app
from asqav.local import LocalQueue
from tests._security_helpers import caught

posix_only = pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")


@posix_only
@pytest.mark.parametrize("umask", [0o000, 0o777])
def test_the_file_has_mode_0600_under_any_umask(tmp_path: Path, umask: int) -> None:
    target = tmp_path / "key.pem"
    old = os.umask(umask)
    try:
        write_private_file(target, b"secret")
    finally:
        os.umask(old)
    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    assert target.read_bytes() == b"secret"


def test_an_existing_file_is_never_overwritten(tmp_path: Path) -> None:
    target = tmp_path / "key.pem"
    target.write_bytes(b"first")
    with pytest.raises(FileExistsError):
        write_private_file(target, b"second")
    assert target.read_bytes() == b"first"


def test_a_failed_write_leaves_no_file(tmp_path: Path) -> None:
    target = tmp_path / "key.pem"
    not_bytes: Any = "secret"
    with pytest.raises(TypeError):
        write_private_file(target, not_bytes)
    assert not target.exists()


@posix_only
def test_a_refused_fchmod_leaves_no_file(monkeypatch, tmp_path: Path) -> None:
    def refuse(fd: int, mode: int) -> None:
        raise OSError("operation not permitted")

    target = tmp_path / "key.pem"
    with monkeypatch.context() as patch:
        patch.setattr(os, "fchmod", refuse)
        with pytest.raises(OSError, match="not permitted"):
            write_private_file(target, b"secret")
    assert not target.exists()
    write_private_file(target, b"secret")
    assert target.read_bytes() == b"secret"


@posix_only
def test_a_wider_mode_is_refused_before_the_data_is_written(monkeypatch, tmp_path: Path) -> None:
    target = tmp_path / "key.pem"
    sizes: list[int] = []
    unlink = os.unlink

    def record(path: str) -> None:
        sizes.append(os.path.getsize(path))
        unlink(path)

    with monkeypatch.context() as patch:
        patch.setattr(os, "fstat", lambda fd: SimpleNamespace(st_mode=0o100644))
        patch.setattr(os, "unlink", record)
        with pytest.raises(PermissionError, match="not 0600"):
            write_private_file(target, b"secret")
    assert sizes == [0] and not target.exists()


def test_a_failed_fdopen_closes_the_descriptor_and_leaves_no_file(
    monkeypatch, tmp_path: Path
) -> None:
    opened: list[int] = []

    def refuse(fd: int, *_args: Any, **_kwargs: Any) -> None:
        opened.append(fd)
        raise OSError("no handle")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fdopen", refuse)
        error = caught(lambda: write_private_file(tmp_path / "key.pem", b"secret"))
    assert "no handle" in str(error)
    assert isinstance(caught(lambda: os.fstat(opened[0])), OSError)
    assert not (tmp_path / "key.pem").exists()


def test_a_file_that_cannot_be_removed_is_reported(monkeypatch, tmp_path: Path) -> None:
    def refuse(path: str) -> None:
        raise PermissionError("cannot remove")

    not_bytes: Any = "secret"
    with monkeypatch.context() as patch:
        patch.setattr(os, "unlink", refuse)
        with pytest.raises(PermissionError, match="cannot remove"):
            write_private_file(tmp_path / "key.pem", not_bytes)


def test_without_posix_modes_neither_file_nor_queue_checks_them(
    monkeypatch, tmp_path: Path
) -> None:
    """Windows has no fchmod and reports 0777 for every folder."""
    folder = tmp_path / "queue"
    folder.mkdir()
    folder.chmod(0o777)
    with monkeypatch.context() as patch:
        patch.setattr(_private_fs, "POSIX_MODES", False)
        patch.delattr(os, "fchmod", raising=False)
        patch.setattr(os, "chmod", lambda *args, **kwargs: None)
        write_private_file(tmp_path / "key.pem", b"secret")
        item_id = LocalQueue(queue_dir=str(folder)).enqueue("agt_1", "api:call", {})
    assert (tmp_path / "key.pem").read_bytes() == b"secret"
    assert (folder / f"{item_id}.json").exists()


def test_without_posix_modes_the_cli_claims_no_mode(monkeypatch, tmp_path: Path) -> None:
    target = tmp_path / "key-0600.pem"
    monkeypatch.setattr(_private_fs, "POSIX_MODES", False)
    result = CliRunner().invoke(app, ["keys", "generate", "--out", str(target)])
    assert result.exit_code == 0, result.output
    written = [line for line in result.output.splitlines() if line.startswith("Private key")]
    assert written == [f"Private key written to {target}."]
    key: Any = load_pem_private_key(target.read_bytes(), password=None)
    key.public_key().verify(key.sign(b"message"), b"message")
