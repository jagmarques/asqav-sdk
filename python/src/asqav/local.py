"""Asqav local mode: queue actions offline as JSON files and sync to the API later."""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

__all__ = ["LocalQueue", "local_sign"]

_DEFAULT_QUEUE_DIR = os.path.join(os.path.expanduser("~"), ".asqav", "queue")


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
        os.chmod(self.queue_dir, 0o700)

        # Queue an action for later sync. Returns the queue item ID.
    def enqueue(
        self,
        agent_id: str,
        action_type: str,
        context: dict[str, Any] | None = None,
    ) -> str:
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
        from ._private_fs import write_private_file

        filepath = self.queue_dir / f"{item_id}.json"
        tmp_path = self.queue_dir / f"{item_id}.json.tmp"
        write_private_file(tmp_path, json.dumps(payload, indent=2).encode("utf-8"))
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
        from .client._transport import _post, _segment

        items = self.list_pending()
        synced = 0
        failed = 0
        errors: list[dict[str, str]] = []

        for item in items:
            item_id = item["id"]
            agent_id = item["agent_id"]
            action_type = item["action_type"]
            context = item.get("context", {})

            try:
                # Same body builder as Agent.sign(): under hash-only the context
                # is digested locally and never sent.
                _post(
                    f"/agents/{_segment(agent_id)}/sign",
                    _build_sign_body(
                        action_type=action_type,
                        context=context,
                        session_id=None,
                        agent_id=agent_id,
                    ),
                )
                # Success - remove from queue
                filepath = self.queue_dir / f"{item_id}.json"
                filepath.unlink(missing_ok=True)
                synced += 1
                if on_progress:
                    on_progress(item_id, True, None)
            except Exception as exc:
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
