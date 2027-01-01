"""The local queue and key file stay readable by their owner only."""

from __future__ import annotations

import os
import stat
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from asqav import local
from tests._security_helpers import caught

posix_only = pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")


@pytest.fixture(scope="module", autouse=True)
def inherited_key(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """A key path the process inherits; the suite must never use it."""
    path = tmp_path_factory.mktemp("inherited") / "key.pem"
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("ASQAV_LOCAL_KEY_PATH", str(path))
        yield path


def test_a_queued_item_is_signed_without_an_inherited_key(
    tmp_path: Path, inherited_key: Path
) -> None:
    local.LocalQueue(queue_dir=str(tmp_path / "queue")).enqueue("agt_1", "api:call", {})
    assert len(list((tmp_path / "queue").glob("*.json"))) == 1
    assert not inherited_key.exists()


@posix_only
@pytest.mark.parametrize("umask", [0o000, 0o777])
def test_a_queued_item_has_mode_0600_under_any_umask(tmp_path: Path, umask: int) -> None:
    folder = tmp_path / "queue"
    old = os.umask(umask)
    try:
        queue = local.LocalQueue(queue_dir=str(folder))
        error = caught(lambda: queue.enqueue("agt_1", "api:call", {"private": "context"}))
    finally:
        os.umask(old)
    assert error is None
    assert [stat.S_IMODE(item.stat().st_mode) for item in folder.glob("*.json")] == [0o600]


def _queue_when_chmod_fails(monkeypatch, folder: Path, mode: int) -> local.LocalQueue:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise PermissionError("operation not permitted")

    folder.mkdir()
    folder.chmod(mode)
    with monkeypatch.context() as patch:
        patch.setattr(os, "chmod", refuse)
        return local.LocalQueue(queue_dir=str(folder))


@posix_only
def test_a_queue_folder_others_can_open_is_refused(monkeypatch, tmp_path: Path) -> None:
    error = caught(lambda: _queue_when_chmod_fails(monkeypatch, tmp_path / "queue", 0o755))
    assert isinstance(error, PermissionError) and "ASQAV_QUEUE_DIR" in str(error)


@posix_only
def test_an_owner_only_queue_folder_is_used(monkeypatch, tmp_path: Path) -> None:
    folder = tmp_path / "queue"
    assert _queue_when_chmod_fails(monkeypatch, folder, 0o700).queue_dir == folder


def test_a_taken_temp_name_is_not_read_as_an_existing_key(monkeypatch, tmp_path: Path) -> None:
    key_path = tmp_path / "local.pem"
    taken = tmp_path / ".local.pem.0badc0de.tmp"
    taken.write_bytes(b"of another process")
    monkeypatch.setenv("ASQAV_LOCAL_KEY_PATH", str(key_path))
    monkeypatch.setattr(local, "uuid4", lambda: SimpleNamespace(hex="0badc0de"))
    error = caught(lambda: local._load_or_create_local_ed25519(tmp_path, False))
    assert isinstance(error, FileExistsError) and str(taken) in str(error)
    assert taken.read_bytes() == b"of another process"
