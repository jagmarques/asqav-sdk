"""Asqav local mode: queue actions offline as JSON files and sync to the API later."""

from __future__ import annotations

import contextlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote
from uuid import uuid4

__all__ = ["LocalQueue", "local_sign"]

_DEFAULT_QUEUE_DIR = os.path.join(os.path.expanduser("~"), ".asqav", "queue")

#: sync() claims an item by renaming it to this suffix; a crashed sync's claim
#: older than _STALE_CLAIM_SECONDS goes back to the queue on the next sync().
_INFLIGHT_SUFFIX = ".json.inflight"
_STALE_CLAIM_SECONDS = 600


def _validated_queue_dir(raw: str) -> Path:
    """Sanitize the queue directory before mkdir/write I/O.

    Expands a leading ``~`` and rejects null bytes and traversal (``..``)
    components so an attacker-influenced ``ASQAV_QUEUE_DIR`` (or ``queue_dir``)
    cannot point the queue's mkdir and item writes at an arbitrary location.
    """
    if "\x00" in raw:
        raise ValueError("queue dir must not contain null bytes")
    expanded = os.path.expanduser(raw)
    if ".." in Path(expanded).parts:
        raise ValueError("queue dir must not contain path traversal ('..')")
    return Path(expanded)


    # Queue for offline action signing with later sync to the Asqav API.
class LocalQueue:

    def __init__(self, queue_dir: str | None = None) -> None:
        resolved = (
            queue_dir
            or os.environ.get("ASQAV_QUEUE_DIR")
            or _DEFAULT_QUEUE_DIR
        )
        self.queue_dir = _validated_queue_dir(resolved)
        self.queue_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        # Items carry agent context: the queue dir is owner-only.
        with contextlib.suppress(OSError):
            self.queue_dir.chmod(0o700)

        # Queue an action for later sync. Returns the queue item ID.
    def enqueue(
        self,
        agent_id: str,
        action_type: str,
        context: dict[str, Any] | None = None,
    ) -> str:
        if not isinstance(agent_id, str) or not agent_id:
            raise ValueError("agent_id must be a non-empty string")
        now = datetime.now(timezone.utc)
        timestamp = now.strftime("%Y%m%d%H%M%S")
        short_id = uuid4().hex[:8]
        item_id = f"{timestamp}_{short_id}"

        payload = {
            "agent_id": agent_id,
            "action_type": action_type,
            "context": context or {},
            "queued_at": now.isoformat(),
            "status": "pending",
        }

        # Write-then-rename: a crash never leaves a truncated .json behind.
        filepath = self.queue_dir / f"{item_id}.json"
        tmp_path = self.queue_dir / f"{item_id}.json.tmp"
        fd = os.open(tmp_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(json.dumps(payload, indent=2))
        os.replace(tmp_path, filepath)
        return item_id

        # List all pending queue items, sorted oldest first.
    def list_pending(self) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for filepath in self.queue_dir.glob("*.json"):
            try:
                data = json.loads(filepath.read_text())
                data["id"] = filepath.stem
                items.append(data)
            except (json.JSONDecodeError, OSError):
                continue
        items.sort(key=lambda x: x.get("queued_at", ""))
        return items

        # Sync pending items to API. Returns summary with synced/failed counts.
    def sync(
        self, on_progress: Callable[[str, bool, str | None], Any] | None = None
    ) -> dict[str, Any]:
        from .client._sign_body import _build_sign_body
        from .client._transport import _post

        self._reclaim_stale_claims()
        items = self.list_pending()
        synced = 0
        failed = 0
        errors: list[dict[str, str]] = []

        for item in items:
            item_id = item["id"]
            claimed = self._claim(item_id)
            if claimed is None:
                continue  # a concurrent sync() owns this item
            agent_id = item["agent_id"]
            action_type = item["action_type"]
            context = item.get("context", {})

            try:
                # Same body builder as Agent.sign(): under hash-only the context
                # is digested locally and never sent.
                _post(
                    f"/agents/{quote(str(agent_id), safe='')}/sign",
                    _build_sign_body(
                        action_type=action_type,
                        context=context,
                        session_id=None,
                        agent_id=agent_id,
                    ),
                )
                claimed.unlink(missing_ok=True)
                synced += 1
                if on_progress:
                    on_progress(item_id, True, None)
            except Exception as exc:
                self._release(claimed, item_id)
                failed += 1
                error_msg = str(exc)
                errors.append({"id": item_id, "error": error_msg})
                if on_progress:
                    on_progress(item_id, False, error_msg)

        return {
            "synced": synced,
            "failed": failed,
            "total": synced + failed,
            "errors": errors,
        }

    def _claim(self, item_id: str) -> Path | None:
        """Atomically take one item; None when another sync() already has it."""
        src = self.queue_dir / f"{item_id}.json"
        dst = self.queue_dir / f"{item_id}{_INFLIGHT_SUFFIX}"
        try:
            os.utime(src)  # the claim's age is measured from now
            os.rename(src, dst)
        except FileNotFoundError:
            return None
        return dst

    def _release(self, claimed: Path, item_id: str) -> None:
        """Put a claimed item back in the queue after a failed send."""
        with contextlib.suppress(FileNotFoundError):
            os.replace(claimed, self.queue_dir / f"{item_id}.json")

    def _reclaim_stale_claims(self) -> None:
        """Requeue claims a crashed sync() left behind."""
        cutoff = time.time() - _STALE_CLAIM_SECONDS
        for claimed in self.queue_dir.glob(f"*{_INFLIGHT_SUFFIX}"):
            with contextlib.suppress(OSError):
                if claimed.stat().st_mtime < cutoff:
                    item_id = claimed.name[: -len(_INFLIGHT_SUFFIX)]
                    self._release(claimed, item_id)

        # Return number of pending items in the queue.
    def count(self) -> int:
        return len(list(self.queue_dir.glob("*.json")))

        # Delete all pending items. Returns number deleted.
    def clear(self) -> int:
        files = list(self.queue_dir.glob("*.json"))
        for filepath in files:
            filepath.unlink(missing_ok=True)
        return len(files)


def local_sign(
    agent_id: str,
    action_type: str,
    context: dict[str, Any] | None = None,
    queue_dir: str | None = None,
) -> str:
    """Convenience function to queue a single action locally.

    Returns the queue item ID.
    """
    queue = LocalQueue(queue_dir=queue_dir)
    return queue.enqueue(agent_id, action_type, context)
