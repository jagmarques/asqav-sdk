"""Asqav local mode: sign Ed25519 receipts offline and queue for API sync."""

from __future__ import annotations

import base64
import contextlib
import errno
import hashlib
import json
import os
import stat
import time
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from . import _private_fs
from ._private_fs import write_private_file
from .client._errors import refuse_lone_surrogate

__all__ = ["LocalQueue", "local_sign"]

_DEFAULT_QUEUE_DIR = os.path.join(os.path.expanduser("~"), ".asqav", "queue")
_DEFAULT_KEY_PATH = os.path.join(os.path.expanduser("~"), ".asqav", "local-ed25519.pem")
_SELF_SIGNED_ISSUER = "self-signed:local"
_LOCAL_POLICY_DIGEST = f"sha256:{hashlib.sha256(_SELF_SIGNED_ISSUER.encode('ascii')).hexdigest()}"
_FIRST_RECEIPT_SEED = "0" * 64
_UNSIGNED_NOTE = (
    "not signed yet; install asqav[verify] for local Ed25519 signing "
    "or run LocalQueue().sync()"
)
_EPHEMERAL_KEYS_MAX = 64
_EPHEMERAL_KEYS: OrderedDict[Path, Any] = OrderedDict()

#: sync() claims an item by renaming it to this suffix; a crashed sync's claim
#: older than _STALE_CLAIM_SECONDS goes back to the queue on the next sync().
_INFLIGHT_SUFFIX = ".json.inflight"
_STALE_CLAIM_SECONDS = 600


class LocalReceiptId(str):
    """Queue item ID carrying its self-signed Ed25519 receipt when available."""

    receipt: dict[str, Any] | None
    jwks: dict[str, Any] | None
    signed: bool
    self_signed: bool

    def __new__(
        cls,
        value: str,
        *,
        receipt: dict[str, Any] | None = None,
        jwks: dict[str, Any] | None = None,
        signed: bool = False,
        self_signed: bool = False,
    ) -> LocalReceiptId:
        obj = super().__new__(cls, value)
        obj.receipt = receipt
        obj.jwks = jwks
        obj.signed = signed
        obj.self_signed = self_signed
        return obj


def _load_ed25519_pem(key_path: Path, serialization: Any, key_cls: Any) -> Any:
    """Load an Ed25519 private key from disk without following symlinks."""
    if key_path.is_symlink():
        raise ValueError(f"local key path must not be a symlink: {key_path}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(key_path, flags)
    except OSError as exc:
        if exc.errno in (errno.ELOOP, getattr(errno, "EMLINK", -1)):
            raise ValueError(f"local key path must not be a symlink: {key_path}") from exc
        raise
    with os.fdopen(fd, "rb") as fh:
        raw = fh.read()
    from cryptography.exceptions import UnsupportedAlgorithm

    try:
        loaded = serialization.load_pem_private_key(raw, password=None)
    except UnsupportedAlgorithm as exc:
        raise ValueError(f"local key at {key_path} is not Ed25519: {exc}") from exc
    if not isinstance(loaded, key_cls):
        raise ValueError(f"local key at {key_path} is not Ed25519")
    return loaded


def _local_key_path(use_default_key: bool) -> Path | None:
    override = os.environ.get("ASQAV_LOCAL_KEY_PATH")
    if override:
        return _validated_queue_dir(override)
    return _validated_queue_dir(_DEFAULT_KEY_PATH) if use_default_key else None


def _load_or_create_local_ed25519(
    queue_dir: Path, use_default_key: bool, *, create: bool = True
) -> Any:
    """Return an Ed25519PrivateKey, or None if cryptography is missing."""
    try:
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    except ImportError:
        return None

    key_path = _local_key_path(use_default_key)
    if not create:
        if key_path is None:
            return None
        try:
            return _load_ed25519_pem(key_path, serialization, Ed25519PrivateKey)
        except FileNotFoundError:
            return None

    if key_path is None:
        key = _EPHEMERAL_KEYS.get(queue_dir)
        if key is not None:
            _EPHEMERAL_KEYS.move_to_end(queue_dir)
            return key
        key = Ed25519PrivateKey.generate()
        _EPHEMERAL_KEYS[queue_dir] = key
        while len(_EPHEMERAL_KEYS) > _EPHEMERAL_KEYS_MAX:
            _EPHEMERAL_KEYS.popitem(last=False)
        return key

    if key_path.is_symlink():
        raise ValueError(f"local key path must not be a symlink: {key_path}")
    if key_path.exists():
        return _load_ed25519_pem(key_path, serialization, Ed25519PrivateKey)

    key = Ed25519PrivateKey.generate()
    key_path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    with contextlib.suppress(OSError):
        key_path.parent.chmod(0o700)
    pem = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    tmp = key_path.parent / f".{key_path.name}.{uuid4().hex[:8]}.tmp"
    write_private_file(tmp, pem)
    try:
        os.link(tmp, key_path)
    except FileExistsError:
        return _load_ed25519_pem(key_path, serialization, Ed25519PrivateKey)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
    return key


def _payload_hash(payload: dict[str, Any]) -> str:
    from .verifier.oracle.canonical import asqav_jcs

    return hashlib.sha256(asqav_jcs(payload)).hexdigest()


def _public_key_material(priv: Any) -> tuple[bytes, str]:
    from cryptography.hazmat.primitives import serialization

    raw_pub = priv.public_key().public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return raw_pub, base64.b64encode(raw_pub).decode("ascii")


def _sign_local_receipt(
    agent_id: str,
    action_type: str,
    context: dict[str, Any],
    now: datetime,
    prev_hash: str,
    priv: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build an Ed25519 self-signed asqav-native receipt and matching JWKS."""
    from .verifier.oracle.canonical import asqav_jcs

    raw_pub, pub_b64 = _public_key_material(priv)
    kid = f"local-ed25519-{hashlib.sha256(raw_pub).hexdigest()[:16]}"

    ctx_bytes = asqav_jcs(context)
    ctx_hash = hashlib.sha256(ctx_bytes).hexdigest()
    payload: dict[str, Any] = {
        "type": "protectmcp:decision",
        "v": 1,
        "issued_at": now.isoformat(),
        "issuer_id": _SELF_SIGNED_ISSUER,
        "agent_id": agent_id,
        "action_ref": f"sha256:{ctx_hash}",
        "context": context,
        "payload_digest": {"hash": ctx_hash, "size": len(ctx_bytes)},
        "policy_digest": _LOCAL_POLICY_DIGEST,
        "previousReceiptHash": prev_hash,
        "decision": "allow",
        "mode": "payload",
        "tool_name": action_type,
        "self_signed": True,
    }
    sig_b64 = base64.b64encode(priv.sign(asqav_jcs(payload))).decode("ascii")
    receipt: dict[str, Any] = {
        "payload": payload,
        "signature": {"alg": "Ed25519", "kid": kid, "sig": sig_b64},
        "anchors": [],
    }
    jwks: dict[str, Any] = {
        "keys": [
            {
                "kid": kid,
                "issuer_id": _SELF_SIGNED_ISSUER,
                "alg": "Ed25519",
                "status": "active",
                "public_key": pub_b64,
            }
        ]
    }
    return receipt, jwks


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
        self._use_default_key = queue_dir is None and not os.environ.get("ASQAV_QUEUE_DIR")
        resolved = (
            queue_dir
            or os.environ.get("ASQAV_QUEUE_DIR")
            or _DEFAULT_QUEUE_DIR
        )
        self.queue_dir = _validated_queue_dir(resolved)
        self.queue_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        # Items carry agent context: on POSIX the queue dir is owner-only,
        # on Windows its access list is not checked
        with contextlib.suppress(OSError):
            self.queue_dir.chmod(0o700)
        mode = stat.S_IMODE(self.queue_dir.stat().st_mode)
        if _private_fs.POSIX_MODES and mode != 0o700:
            raise PermissionError(
                f"refusing queue dir {self.queue_dir}: mode is {mode:04o}, not 0700; "
                "point ASQAV_QUEUE_DIR at a directory this user owns"
            )

    def _latest_receipt_hash(self, agent_id: str) -> str:
        for item in reversed(self.list_pending()):
            if item.get("agent_id") != agent_id:
                continue
            rcpt = item.get("receipt")
            if isinstance(rcpt, dict) and isinstance(rcpt.get("payload"), dict):
                return _payload_hash(rcpt["payload"])
        return _FIRST_RECEIPT_SEED

        # Queue an action for later sync and self-sign offline when possible.
    def enqueue(
        self,
        agent_id: str,
        action_type: str,
        context: dict[str, Any] | None = None,
    ) -> str:
        if not isinstance(agent_id, str) or not agent_id:
            raise ValueError("agent_id must be a non-empty string")
        refuse_lone_surrogate(
            {"agent_id": agent_id, "action_type": action_type, "context": context}
        )
        now = datetime.now(timezone.utc)
        timestamp = now.strftime("%Y%m%d%H%M%S")
        short_id = uuid4().hex[:8]
        item_id = f"{timestamp}_{short_id}"
        ctx = context or {}

        priv = _load_or_create_local_ed25519(self.queue_dir, self._use_default_key)
        receipt: dict[str, Any] | None = None
        jwks: dict[str, Any] | None = None
        if priv is not None:
            receipt, jwks = _sign_local_receipt(
                agent_id, action_type, ctx, now, self._latest_receipt_hash(agent_id), priv
            )

        payload: dict[str, Any] = {
            "agent_id": agent_id,
            "action_type": action_type,
            "context": ctx,
            "queued_at": now.isoformat(),
            "status": "pending",
            "signed": receipt is not None,
            "self_signed": receipt is not None,
        }
        if receipt is not None and jwks is not None:
            payload["receipt"] = receipt
            payload["jwks"] = jwks
        else:
            payload["note"] = _UNSIGNED_NOTE

        # Write-then-rename: a crash never leaves a truncated .json behind.
        filepath = self.queue_dir / f"{item_id}.json"
        tmp_path = self.queue_dir / f"{item_id}.json.tmp"
        write_private_file(tmp_path, json.dumps(payload, indent=2).encode("utf-8"))
        os.replace(tmp_path, filepath)
        return LocalReceiptId(
            item_id,
            receipt=receipt,
            jwks=jwks,
            signed=receipt is not None,
            self_signed=receipt is not None,
        )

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
                    f"/agents/{_segment(agent_id)}/sign",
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
    """Self-sign an action locally with Ed25519 and queue for cloud sync."""
    queue = LocalQueue(queue_dir=queue_dir)
    return queue.enqueue(agent_id, action_type, context)
