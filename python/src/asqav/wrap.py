"""asqav wrap: sign MCP tool calls on a stdio pipe before they are passed on.
A line that parsers may read differently is passed on, signed as unread."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import signal
import subprocess
import sys
import threading
from collections.abc import Iterator
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Any
from uuid import uuid4

from . import local
from .strict_json import reject_duplicate_members

fcntl: ModuleType | None
try:
    fcntl = import_module("fcntl")
except ImportError:  # Windows: no advisory lock, so a chain is never resumed
    fcntl = None

FORMAT = "asqav-local-chain"
_TRAILER = b"\n]}\n"
_SEED = "0" * 64
_TOOL_CALL, _UNREAD, _END = "tool_call", "unread_line", "end"
_NEEDS_CRYPTO = 'local signing needs cryptography; run pip install "asqav[verify]"'


class ChainError(Exception):
    """The chain file cannot be used, read or extended."""


def _payload_hash(payload: dict[str, Any]) -> str:
    from .verifier.oracle.canonical import asqav_jcs

    return hashlib.sha256(asqav_jcs(payload)).hexdigest()


def _public_key(priv: Any) -> str:
    from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

    raw = priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    return base64.b64encode(raw).decode("ascii")


def _local_key() -> Any:
    priv = local._load_or_create_local_ed25519(Path(local._DEFAULT_QUEUE_DIR), True)
    if priv is None:
        raise ChainError(_NEEDS_CRYPTO)
    return priv


def local_public_key() -> str | None:
    """This machine's signing key, or None; never creates one."""
    path = os.environ.get("ASQAV_LOCAL_KEY_PATH") or local._DEFAULT_KEY_PATH
    return _public_key(_local_key()) if Path(path).expanduser().exists() else None


class Chain:
    """Append-only receipt file that is complete JSON after every receipt."""

    def __init__(self, path: Path, priv: Any, agent_id: str) -> None:
        self._path, self._priv, self._agent_id = path, priv, agent_id
        self._lock = threading.Lock()
        self._prev, self._end, self._size, self._ended = _SEED, 0, 0, False
        self.counts = {_TOOL_CALL: 0, _UNREAD: 0, _END: 0}
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        if fcntl is None:
            flags |= os.O_EXCL | getattr(os, "O_BINARY", 0)
        self._fd = os.open(path, flags, 0o600)
        try:
            self._resume(path)
        except BaseException:
            os.close(self._fd)
            raise

    def _resume(self, path: Path) -> None:
        if fcntl is not None:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise ChainError(f"{path} is in use by another asqav wrap") from exc
        raw = path.read_bytes()
        if not raw:
            return
        doc = parse_chain(raw)
        report = verify_chain(doc, _public_key(self._priv))
        if report["problems"] or not raw.endswith(_TRAILER):
            why = "; ".join(report["problems"][:1]) or "unexpected end of file"
            raise ChainError(f"{path} is not a chain of this key: {why}")
        self._prev = _payload_hash(doc["receipts"][-1]["payload"])
        self._end, self._size = len(raw) - len(_TRAILER), len(raw)

    def append(self, event: str, name: str, context: dict[str, Any]) -> None:
        """Sign one receipt and write it; raises when it is not in the file."""
        with self._lock:
            if self._ended:
                raise OSError("the run has ended")
            self._ended = event == _END
            receipt, jwks = local._sign_local_receipt(
                self._agent_id,
                name,
                {"event": event, **context},
                datetime.now(timezone.utc),
                self._prev,
                self._priv,
            )
            head = b","
            if self._end == 0:
                keys = json.dumps(jwks)
                head = f'{{"format":"{FORMAT}","version":1,"jwks":{keys},"receipts":['.encode()
            body = head + b"\n" + json.dumps(receipt).encode("ascii")
            self._write(body + _TRAILER)
            self._prev = _payload_hash(receipt["payload"])
            self._end += len(body)
            self.counts[event] += 1

    def _check_file(self) -> None:
        """Raise when the path no longer names the file as it was left."""
        opened = os.fstat(self._fd)
        same = os.path.samestat(os.stat(self._path), opened)
        if not same or opened.st_size != self._size:
            raise OSError(f"{self._path} was replaced or changed during the run")

    def _write(self, data: bytes) -> None:
        self._check_file()
        try:
            self._write_at_end(data)
        except OSError:
            # A full disk must not leave half a receipt behind.
            os.ftruncate(self._fd, self._end)
            if self._end:
                self._write_at_end(_TRAILER)
            raise
        finally:
            self._size = os.fstat(self._fd).st_size

    def _write_at_end(self, data: bytes) -> None:
        os.lseek(self._fd, self._end, os.SEEK_SET)
        _write_all(self._fd, data)


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view) :]


def _member(obj: dict[str, Any], name: str) -> Any:
    """Read a member as a case-blind parser (Go) would; refuse two hits."""
    hits = [value for key, value in obj.items() if key.casefold() == name]
    if len(hits) > 1:
        raise ValueError(f"ambiguous member {name}")
    return hits[0] if hits else None


def _no_constant(literal: str) -> Any:
    raise ValueError(f"{literal} is not JSON")


def read_calls(line: bytes) -> tuple[list[tuple[str, Any]], list[Any]]:
    """Return the tool calls of one line and the ids that expect an answer.
    ValueError or RecursionError means that parsers may disagree on the line."""
    if b"\r" in line.removesuffix(b"\n").removesuffix(b"\r"):
        # JSON allows a CR between tokens, but some readers end the line there.
        raise ValueError("a CR inside the line")
    doc = json.loads(
        line.decode("utf-8"),
        object_pairs_hook=reject_duplicate_members,
        parse_constant=_no_constant,
    )
    calls, ids = [], []
    for message in doc if isinstance(doc, list) else [doc]:
        if not isinstance(message, dict):
            raise ValueError("a message that is not an object")
        method, request_id = _member(message, "method"), _member(message, "id")
        if method is not None and request_id is not None:
            if not isinstance(request_id, (str, int)):
                raise ValueError("an id that is neither a string nor an integer")
            ids.append(request_id)
        if method == "tools/call":
            params = _member(message, "params")
            name = _member(params, "name") if isinstance(params, dict) else None
            if not isinstance(name, str):
                raise ValueError("tools/call without a tool name")
            calls.append((name, request_id))
    return calls, ids


class _Port:
    """One writable end of a pipe, shared by both directions."""

    def __init__(self, fd: int) -> None:
        self._fd, self._open, self._lock = fd, True, threading.Lock()

    def send(self, data: bytes) -> None:
        with self._lock:
            if not self._open:
                raise BrokenPipeError
            _write_all(self._fd, data)

    def close(self) -> None:
        with self._lock:
            if self._open:
                self._open = False
                os.close(self._fd)


def _lines(fd: int) -> Iterator[bytes]:
    parts: list[bytes] = []
    while chunk := os.read(fd, 65536):
        *whole, rest = chunk.split(b"\n")
        for piece in whole:
            yield b"".join([*parts, piece, b"\n"])
            parts = []
        parts.append(rest)
    if tail := b"".join(parts):
        yield tail


def _sign_line(chain: Chain, line: bytes, context: dict[str, Any]) -> list[Any]:
    """Sign what the line holds; return the ids to refuse, empty when signed."""
    ids: list[Any] = []
    context = {**context, "message_digest": f"sha256:{hashlib.sha256(line).hexdigest()}"}
    try:
        calls, ids = read_calls(line)
    except (ValueError, RecursionError):
        if b"{" in line:
            chain.append(_UNREAD, "asqav:unread-line", context)
        return []
    for name, request_id in calls:
        try:
            chain.append(_TOOL_CALL, name, {**context, "request_id": json.dumps(request_id)})
        except (OSError, ValueError) as exc:
            print(f"asqav wrap: call not signed, not passed on: {exc}", file=sys.stderr)
            return ids or [None]
    return []


def _refusal(request_id: Any) -> bytes:
    error = {"code": -32001, "message": "asqav wrap: call not signed, not passed on"}
    return json.dumps({"jsonrpc": "2.0", "id": request_id, "error": error}).encode() + b"\n"


def _pump(source: int, target: _Port, back: _Port, chain: Chain, context: dict[str, Any]) -> None:
    try:
        for line in _lines(source):
            refused = _sign_line(chain, line, context)
            if not refused:
                target.send(line)
            for request_id in refused:
                if request_id is not None:
                    back.send(_refusal(request_id))
    except OSError as exc:
        if not isinstance(exc, BrokenPipeError):
            print(f"asqav wrap: relay stopped: {exc}", file=sys.stderr)


def _relay(command: list[str], chain: Chain, session: str) -> int:
    try:
        child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
    except OSError as exc:
        print(f"asqav wrap: cannot start {command[0]}: {exc}", file=sys.stderr)
        return 127
    assert child.stdin is not None and child.stdout is not None

    def forward(signum: int, _frame: Any) -> None:
        # A terminal already sends Ctrl-C to the child itself.
        if signum != signal.SIGINT or not os.isatty(0):
            child.send_signal(signum)

    for name in ("SIGTERM", "SIGHUP", "SIGINT"):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), forward)

    to_child, to_parent = _Port(os.dup(child.stdin.fileno())), _Port(os.dup(1))
    child.stdin.close()

    def inbound() -> None:
        try:
            _pump(0, to_child, to_parent, chain, {"session": session, "direction": "to_command"})
        finally:
            to_child.close()

    threading.Thread(target=inbound, daemon=True).start()
    context = {"session": session, "direction": "from_command"}
    _pump(child.stdout.fileno(), to_parent, to_child, chain, context)
    child.stdout.close()
    # The relay may have stopped early; without this the command waits forever.
    to_child.close()
    code = child.wait()
    return code if code >= 0 else 128 - code


def run_wrap(command: list[str], out: str, agent_id: str | None = None) -> int:
    """Run the command with signed stdio; return its exit code."""
    agent_id = agent_id or f"wrap:{Path(command[0]).name}"
    try:
        agent_id.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ChainError("the agent name is not UTF-8; pass another --agent") from exc
    priv = _local_key()
    chain = Chain(Path(out), priv, agent_id)
    session = uuid4().hex
    code = _relay(command, chain, session)
    chain.append(_END, "asqav:wrap-end", {"session": session, "exit_code": code})
    print(
        f"asqav wrap: {chain.counts[_TOOL_CALL]} tool calls signed, "
        f"{chain.counts[_UNREAD]} unread lines, key {_public_key(priv)}, file {out}",
        file=sys.stderr,
    )
    return code


def parse_chain(raw: bytes) -> dict[str, Any]:
    """Parse a chain file strictly; ChainError when it is not one."""
    try:
        doc = json.loads(raw.decode("utf-8"), object_pairs_hook=reject_duplicate_members)
    except (ValueError, RecursionError) as exc:
        raise ChainError(f"not a readable chain file: {exc}") from exc
    if not isinstance(doc, dict) or doc.get("format") != FORMAT or doc.get("version") != 1:
        raise ChainError(f"not an {FORMAT} file of version 1")
    if not isinstance(doc.get("receipts"), list) or not doc["receipts"]:
        raise ChainError("the chain holds no receipts")
    return doc


def _file_key(doc: dict[str, Any]) -> str:
    try:
        (entry,) = doc["jwks"]["keys"]
        key = entry["public_key"]
        if len(base64.b64decode(key, validate=True)) != 32:
            raise ValueError("not 32 bytes")
    except (KeyError, TypeError, ValueError) as exc:
        raise ChainError("the chain file names no single Ed25519 key") from exc
    return str(key)


def _failed_axes(axes: list[dict[str, Any]]) -> list[str]:
    # Two checks cannot run here: a local receipt has no external timestamp,
    # and the caller compares the link with the receipt before it.
    skippable = {"anchors", "chain"}
    failed = [
        f"{axis['name']}: {axis['note']}"
        for axis in axes
        if axis["result"] != "PASS"
        and not (axis["result"] == "SKIPPED" and axis["name"] in skippable)
    ]
    if not any(axis["name"] == "signature" for axis in axes):
        failed.append("signature: not checked")
    return failed


def verify_chain(doc: dict[str, Any], public_key: str | None = None) -> dict[str, Any]:
    """Check signatures and links under public_key, else the file's own key."""
    from .verifier.verify_receipt import run_structured

    key = public_key or _file_key(doc)
    problems: list[str] = []
    counts = {_TOOL_CALL: 0, _UNREAD: 0, _END: 0}
    open_runs: list[int] = []
    run, event, prev = None, _END, _SEED
    for number, receipt in enumerate(doc["receipts"], 1):
        payload = receipt.get("payload") if isinstance(receipt, dict) else None
        signature = receipt.get("signature") if isinstance(receipt, dict) else None
        if not isinstance(payload, dict) or not isinstance(signature, dict):
            problems.append(f"receipt {number}: not a receipt")
            break
        jwk = {
            "kid": signature.get("kid"),
            "issuer_id": local._SELF_SIGNED_ISSUER,
            "alg": "Ed25519",
            "status": "active",
            "public_key": key,
        }
        failed = _failed_axes(run_structured(receipt, {"keys": [jwk]})["axes"])
        if receipt.get("anchors") != [] or failed:
            problems.append(f"receipt {number}: {'; '.join(failed) or 'unexpected anchors'}")
            break
        if payload.get("previousReceiptHash") != prev:
            problems.append(f"receipt {number}: does not follow receipt {number - 1}")
            break
        context = payload.get("context")
        if not isinstance(context, dict) or str(context.get("event")) not in counts:
            problems.append(f"receipt {number}: unknown event")
            break
        if event != _END and context.get("session") != run:
            open_runs.append(number - 1)
        run, event = context.get("session"), str(context["event"])
        counts[event] += 1
        prev = _payload_hash(payload)
    if event != _END and not problems:
        open_runs.append(len(doc["receipts"]))
    return {
        "receipts": len(doc["receipts"]),
        "tool_calls": counts[_TOOL_CALL],
        "unread_lines": counts[_UNREAD],
        "open_runs": open_runs,
        "public_key": key,
        "problems": problems,
    }


def verify_file(path: str, *, strict: bool, public_key: str | None = None) -> dict[str, Any]:
    """Verify a chain file; strict also refuses what the file leaves open."""
    try:
        import_module("cryptography")
    except ImportError as exc:
        raise ChainError(_NEEDS_CRYPTO) from exc
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise ChainError(f"cannot read {path}: {exc}") from exc
    trusted = public_key or local_public_key()
    doc = parse_chain(raw)
    if public_key is None and trusted != _file_key(doc):
        trusted = None
    report = verify_chain(doc, trusted)
    report["key_trusted"] = trusted is not None
    if strict and not report["problems"]:
        last = ", ".join(map(str, report["open_runs"]))
        checks = {
            "the signing key is not this machine's; pass --public-key": trusted is None,
            "no tool call was recorded": report["tool_calls"] == 0,
            "lines that could not be read were passed on": report["unread_lines"] > 0,
            f"a run has no end receipt, calls may be missing after receipt {last}": last != "",
        }
        report["problems"] = [text for text, failed in checks.items() if failed]
    report["status"] = "INVALID" if report["problems"] else "VALID"
    return report
