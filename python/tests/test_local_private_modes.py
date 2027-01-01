"""The local queue and key file stay readable by their owner only."""

from __future__ import annotations

import os
import stat
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from asqav import local
from tests._security_helpers import caught

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")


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


@pytest.mark.parametrize(("mode", "refused"), [(0o755, True), (0o700, False)])
def test_a_queue_folder_others_can_open_is_refused(
    monkeypatch, tmp_path: Path, mode: int, refused: bool
) -> None:
    def refuse(*_args: Any, **_kwargs: Any) -> None:
        raise PermissionError("operation not permitted")

    folder = tmp_path / "queue"
    folder.mkdir()
    folder.chmod(mode)
    with monkeypatch.context() as patch:
        patch.setattr(os, "chmod", refuse)
        error = caught(lambda: local.LocalQueue(queue_dir=str(folder)))
    assert isinstance(error, PermissionError) is refused
    assert error is None or "ASQAV_QUEUE_DIR" in str(error)


def test_a_taken_temp_name_is_not_read_as_an_existing_key(monkeypatch, tmp_path: Path) -> None:
    key_path = tmp_path / "local.pem"
    taken = tmp_path / ".local.pem.0badc0de.tmp"
    taken.write_bytes(b"of another process")
    monkeypatch.setenv("ASQAV_LOCAL_KEY_PATH", str(key_path))
    monkeypatch.setattr(local, "uuid4", lambda: SimpleNamespace(hex="0badc0de"))
    error = caught(lambda: local._load_or_create_local_ed25519(tmp_path, False))
    assert isinstance(error, FileExistsError) and str(taken) in str(error)
    assert taken.read_bytes() == b"of another process"
