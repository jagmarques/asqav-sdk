"""asqav wrap: sign MCP tool calls on a stdio pipe before they are passed on.
A line that parsers may read differently is passed on, signed as unread."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import queue
import select
import selectors
import signal
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import ExitStack, closing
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
_TOOL_CALL, _UNREAD, _END = "tool_call", "unread_line", "end"
_NEEDS_CRYPTO = 'local signing needs cryptography; run pip install "asqav[verify]"'


class ChainError(Exception):
    """The chain file cannot be used, read or extended."""


def _local_key() -> Any:
    priv = local._load_or_create_local_ed25519(Path(local._DEFAULT_QUEUE_DIR), True)
    if priv is None:
        raise ChainError(_NEEDS_CRYPTO)
    return priv


def local_public_key() -> str | None:
    """This machine's signing key, or None; never creates one."""
    try:
        from cryptography.exceptions import UnsupportedAlgorithm
    except ImportError as exc:
        raise ChainError(_NEEDS_CRYPTO) from exc
    try:
        priv = local._load_or_create_local_ed25519(
            Path(local._DEFAULT_QUEUE_DIR), True, create=False
        )
        return None if priv is None else local._public_key_material(priv)[1]
    except (OSError, ValueError, TypeError, UnsupportedAlgorithm) as exc:
        raise ChainError(f"cannot load local signing key: {exc}") from exc


class Chain:
    """Append-only receipt file that is complete JSON after every receipt."""

    def __init__(self, path: Path, priv: Any, agent_id: str) -> None:
        self._path, self._priv, self._agent_id = path, priv, agent_id
        self._lock = threading.Lock()
        self._file_lock = threading.Lock()
        self._prev, self._end, self._size, self._ended = local._FIRST_RECEIPT_SEED, 0, 0, False
        self.counts = {_TOOL_CALL: 0, _UNREAD: 0, _END: 0}
        flags = os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0)
        if fcntl is None:
            flags |= os.O_EXCL | getattr(os, "O_BINARY", 0)
        self._fd = os.open(path, flags, 0o600)
        try:
            self._resume(path)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        with self._file_lock:
            if self._fd >= 0:
                fd, self._fd = self._fd, -1
                os.close(fd)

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
        report = verify_chain(doc, local._public_key_material(self._priv)[1])
        if report["problems"] or not raw.endswith(_TRAILER):
            why = "; ".join(report["problems"][:1]) or "unexpected end of file"
            raise ChainError(f"{path} is not a chain of this key: {why}")
        self._prev = local._payload_hash(doc["receipts"][-1]["payload"])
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
            with self._file_lock:
                if self._fd < 0:
                    raise OSError("the chain is closed")
                self._write(body + _TRAILER)
            self._prev = local._payload_hash(receipt["payload"])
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
            # A full disk must not leave half a receipt behind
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
        written = os.write(fd, view)
        if written == 0:
            raise OSError("write made no progress")
        view = view[written:]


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
        # JSON allows a CR between tokens, but some readers end the line there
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
        self._fd, self._open, self._active = fd, True, 0
        self._lock, self._write_lock = threading.Lock(), threading.Lock()

    def send(self, data: bytes) -> None:
        with self._lock:
            if not self._open:
                raise BrokenPipeError
            self._active += 1
        try:
            with self._write_lock:
                _write_all(self._fd, data)
        finally:
            with self._lock:
                self._active -= 1
                close = not self._open and self._active == 0
            if close:
                os.close(self._fd)

    def close(self) -> None:
        with self._lock:
            if not self._open:
                return
            self._open = False
            close = self._active == 0
        if close:
            os.close(self._fd)


_READ_SIZE = 65536
_QUEUE_DEPTH = 16
_LOOKAHEAD = 4


def _chunks(fd: int, size: int = _READ_SIZE) -> Iterator[bytes]:
    while chunk := os.read(fd, size):
        yield chunk


def _lines(fd: int) -> Iterator[bytes]:
    yield from _split_lines(_chunks(fd))


def _split_lines(chunks: Iterator[bytes]) -> Iterator[bytes]:
    parts: list[bytes] = []
    for chunk in chunks:
        *whole, rest = chunk.split(b"\n")
        for piece in whole:
            yield b"".join([*parts, piece, b"\n"])
            parts = []
        parts.append(rest)
    if tail := b"".join(parts):
        yield tail


def _sign_line(
    chain: Chain | _RelayChain, line: bytes, context: dict[str, Any],
) -> list[Any]:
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


def _terminate(child: subprocess.Popen[bytes]) -> None:
    child.terminate()
    try:
        child.wait(timeout=1)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait(timeout=1)


def _poll_hangup(fd: int) -> bool:
    observer = select.poll()
    observer.register(fd, select.POLLIN | select.POLLHUP | select.POLLERR)
    return any(
        ready == fd and bool(flags & select.POLLHUP)
        and not flags & (select.POLLERR | select.POLLNVAL)
        for ready, flags in observer.poll(0)
    )


def _kqueue_hangup(fd: int) -> bool:
    event = select.kevent(fd, filter=select.KQ_FILTER_READ, flags=select.KQ_EV_ADD)
    with closing(select.kqueue()) as kq:
        return any(
            item.ident == fd and bool(item.flags & select.KQ_EV_EOF)
            and not item.flags & select.KQ_EV_ERROR
            for item in kq.control([event], 1, 0)
        )


def _epoll_hangup(fd: int) -> bool:
    with select.epoll() as ep:
        ep.register(fd, select.EPOLLIN)
        return any(
            ready == fd and bool(flags & select.EPOLLHUP) and not flags & select.EPOLLERR
            for ready, flags in ep.poll(0)
        )


def _pipe_hangup(fd: int) -> bool:
    # A probe may exist yet reject pipes, even after a successful registration
    faults = []
    for probe in (_poll_hangup, _kqueue_hangup, _epoll_hangup):
        try:
            return probe(fd)
        except (AttributeError, OSError, TypeError, ValueError, NotImplementedError) as exc:
            faults.append(f"{probe.__name__}: {exc}")
    raise OSError("no hangup probe works: " + "; ".join(faults))


_OutputQueue = queue.Queue[bytes | bytearray | None]


class _RelayState:
    def __init__(self, child: subprocess.Popen[bytes]) -> None:
        self.child = child
        self.output_source = child.stdout
        # Why the last hangup probe gave no answer
        self.probe_fault: str | None = None
        # Without hangup notifications, reserve smaller reads for EOF lookahead
        self.lookahead = _LOOKAHEAD if self.writers_closed() is None else 1
        self.buffered = 0
        self.waiting_for_bytes = False
        self.tail: bytearray | None = None
        self.lock = threading.Condition()
        self.stopped, self.active = False, 0
        self.output_done, self.output_eof = False, False
        self.output_progress = time.monotonic()
        self.read_elapsed = 0.0
        self.read_started: float | None = time.monotonic()
        self.terminated = threading.Event()
        self.error: BaseException | None = None

    def writers_closed(self) -> bool | None:
        # The state lock also guards reader close and descriptor reuse
        self.probe_fault = None
        source = self.output_source
        if source is None or source is not self.child.stdout:
            return None
        try:
            fd = source.fileno()
            if not stat.S_ISFIFO(os.fstat(fd).st_mode):
                return None
            return _pipe_hangup(fd)
        except (AttributeError, OSError, TypeError, ValueError, NotImplementedError) as exc:
            self.probe_fault = str(exc)
            return None

    def read_clock(self) -> float:
        # Exclude queue backpressure from the active-read budget
        extra = 0.0 if self.read_started is None else time.monotonic() - self.read_started
        return self.read_elapsed + extra

    def pause_read(self, paused: bool) -> None:
        with self.lock:
            self.read_elapsed = self.read_clock()
            self.read_started = None if paused else time.monotonic()
            self.lock.notify_all()

    def buffer_output(self, chunk: bytes, chunks: _OutputQueue) -> bool:
        # Keep the byte limit even when many short reads fill all queue slots
        with self.lock:
            self.pause_read(True)
            self.waiting_for_bytes = True
            try:
                while not self.stopped and self.buffered + len(chunk) > _QUEUE_DEPTH * _READ_SIZE:
                    self.lock.wait(timeout=0.05)
            finally:
                self.waiting_for_bytes = False
            if self.stopped:
                return False
            block = bytearray(chunk)
            try:
                chunks.put_nowait(block)
                self.tail = block
            except queue.Full:
                if self.tail is None:
                    raise
                self.tail.extend(chunk)
            self.buffered += len(chunk)
            self.pause_read(chunks.qsize() >= _QUEUE_DEPTH)
            return True

    def take_output(self, block: bytearray, chunks: _OutputQueue) -> bytes:
        with self.lock:
            if self.tail is block:
                self.tail = None
            self.buffered -= len(block)
            self.pause_read(self.waiting_for_bytes or chunks.qsize() >= _QUEUE_DEPTH)
            return bytes(block)

    def begin(self) -> bool:
        with self.lock:
            if self.stopped:
                return False
            self.active += 1
            return True

    def progress(self) -> None:
        with self.lock:
            if not self.stopped:
                self.output_progress = time.monotonic()
                self.lock.notify_all()

    def finish(self) -> None:
        with self.lock:
            self.active -= 1
            self.lock.notify_all()

    def fail(self, error: BaseException) -> None:
        with self.lock:
            if self.error is not None:
                return
            self.error, self.stopped = error, True
            self.lock.notify_all()
        try:
            _terminate(self.child)
        finally:
            self.terminated.set()

    def stop(self) -> None:
        with self.lock:
            self.stopped = True
            done = self.lock.wait_for(lambda: self.active == 0, timeout=3)
        if not done:
            self.fail(ChainError("relay did not stop"))


class _RelayChain:
    def __init__(self, chain: Chain, state: _RelayState, outbound: bool) -> None:
        self.chain, self.state, self.outbound = chain, state, outbound

    def append(self, event: str, name: str, context: dict[str, Any]) -> None:
        with self.state.lock:
            if self.state.stopped:
                raise ChainError("relay stopped before signing")
        self.chain.append(event, name, context)
        if self.outbound:
            self.state.progress()


def _pump_line(
    line: bytes, target: _Port, back: _Port, chain: Chain,
    context: dict[str, Any], state: _RelayState,
) -> None:
    try:
        signing = _RelayChain(chain, state, context["direction"] == "from_command")
        refused = _sign_line(signing, line, context)
        if state.stopped:
            return
        if not refused:
            try:
                target.send(line)
            except BrokenPipeError:
                if context["direction"] == "to_command" and state.child.poll() is not None:
                    return
                raise
        if context["direction"] == "from_command":
            state.progress()
        for request_id in refused:
            if state.stopped:
                return
            if request_id is not None:
                back.send(_refusal(request_id))
    except BaseException as exc:
        state.fail(exc)
    finally:
        state.finish()


def _pump(
    source: int | Iterator[bytes], target: _Port, back: _Port, chain: Chain,
    context: dict[str, Any], state: _RelayState,
) -> None:
    try:
        for line in _lines(source) if isinstance(source, int) else source:
            if not state.begin():
                return
            _pump_line(line, target, back, chain, context, state)
            if state.stopped:
                return
    except BaseException as exc:
        if not state.stopped:
            state.fail(exc)


def _queue_output(
    chunk: bytes | None, chunks: _OutputQueue, state: _RelayState,
) -> bool:
    if state.lookahead > 1 and chunk is not None:
        return state.buffer_output(chunk, chunks)
    state.pause_read(True)
    try:
        with state.lock:
            # Only the reader thread puts, so a free slot stays free
            while not state.stopped and chunks.full():
                state.lock.wait(timeout=0.05)
            if state.stopped:
                return False
            chunks.put_nowait(chunk)
            return True
    finally:
        state.pause_read(False)


def _output_chunks(fd: int, state: _RelayState) -> Iterator[bytes]:
    size = _READ_SIZE // state.lookahead
    if os.name != "posix":
        yield from _chunks(fd, size)
        return
    os.set_blocking(fd, False)
    with selectors.DefaultSelector() as observer:
        observer.register(fd, selectors.EVENT_READ)
        while not state.stopped:
            if not observer.select(timeout=0.05):
                continue
            try:
                yield from _chunks(fd, size)
            except BlockingIOError:
                continue
            return


def _read_output(
    source: Any, chunks: _OutputQueue, state: _RelayState,
) -> None:
    try:
        for chunk in _output_chunks(source.fileno(), state):
            if not _queue_output(chunk, chunks, state):
                return
        with state.lock:
            if state.stopped:
                return
            state.output_eof = True
            state.lock.notify_all()
        _queue_output(None, chunks, state)
    except BaseException as exc:
        if not state.stopped:
            state.fail(exc)
    finally:
        try:
            with state.lock:
                state.output_source = None
                source.close()
        except BaseException as exc:
            state.fail(exc)


def _queued_chunks(
    chunks: _OutputQueue, state: _RelayState,
) -> Iterator[bytes]:
    while not state.stopped:
        try:
            chunk = chunks.get(timeout=0.05)
        except queue.Empty:
            continue
        with state.lock:
            state.lock.notify_all()
        if chunk is None:
            return
        yield state.take_output(chunk, chunks) if isinstance(chunk, bytearray) else chunk


def _relay_error(text: str, probe_fault: str | None) -> ChainError:
    return ChainError(text if probe_fault is None else f"{text} (hangup unknown: {probe_fault})")


def _await_relay(state: _RelayState) -> None:
    exited: float | None = None
    read_at_exit = 0.0
    while True:
        code = state.child.poll()
        with state.lock:
            if state.error is not None or state.output_done:
                return
            now = time.monotonic()
            if code is not None:
                if exited is None:
                    exited = now
                    read_at_exit = state.read_clock()
                pending = not state.output_eof
                active_expired = state.read_clock() - read_at_exit >= 1
                wall_expired = now - exited >= 3
                if pending and (active_expired or wall_expired):
                    pending = not state.writers_closed()
                if pending and active_expired:
                    error = _relay_error(
                        f"command exited with status {code}, but stdout did not reach EOF within "
                        "1 second of reading; output may be incomplete",
                        state.probe_fault,
                    )
                    break
                if pending and wall_expired:
                    error = _relay_error(
                        f"command exited with status {code}, but stdout did not reach EOF within "
                        "3 seconds while reading or waiting on backlog; output may be incomplete",
                        state.probe_fault,
                    )
                    break
                if now - max(exited, state.output_progress) >= 3:
                    error = ChainError("stdout processing stalled for 3 seconds")
                    break
            state.lock.wait(timeout=0.05)
    state.fail(error)


def _reap_child(state: _RelayState) -> int:
    if state.error is not None:
        done = state.terminated.wait(timeout=3)
        code = state.child.poll()
        if not done or code is None:
            raise ChainError("relay stopped: command termination did not complete")
        return code
    return state.child.wait()


def _relay(command: list[str], chain: Chain, session: str) -> int:
    try:
        child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0)
    except OSError as exc:
        print(f"asqav wrap: cannot start {command[0]}: {exc}", file=sys.stderr)
        return 127
    state = _RelayState(child)
    try:
        with ExitStack() as cleanup:
            _run_pumps(state, chain, session, cleanup)
    except (OSError, RuntimeError, ValueError) as exc:
        state.fail(exc)
    code = _reap_child(state)
    if state.error is not None:
        raise ChainError(f"relay stopped: {state.error}") from state.error
    return code if code >= 0 else 128 - code


def _close_input(port: _Port, state: _RelayState) -> None:
    # Shutdown owns the port if it started before stdin reached EOF
    if not state.begin():
        return
    try:
        port.close()
    except BaseException as exc:
        state.fail(exc)
    finally:
        state.finish()


def _run_pumps(state: _RelayState, chain: Chain, session: str, cleanup: ExitStack) -> None:
    child = state.child
    assert child.stdin is not None and child.stdout is not None
    cleanup.callback(child.stdin.close)
    cleanup.callback(child.stdout.close)

    def forward(signum: int, _frame: Any) -> None:
        # A terminal already sends Ctrl-C to the child itself
        if signum != signal.SIGINT or not os.isatty(0):
            child.send_signal(signum)

    for name in ("SIGTERM", "SIGHUP", "SIGINT"):
        if hasattr(signal, name):
            sig = getattr(signal, name)
            previous = signal.signal(sig, forward)
            cleanup.callback(signal.signal, sig, previous)

    to_child = _Port(os.dup(child.stdin.fileno()))
    cleanup.callback(to_child.close)
    to_parent = _Port(os.dup(1))
    cleanup.callback(to_parent.close)
    child.stdin.close()

    chunks: _OutputQueue = queue.Queue(maxsize=_QUEUE_DEPTH * state.lookahead)

    def inbound() -> None:
        try:
            context = {"session": session, "direction": "to_command"}
            _pump(0, to_child, to_parent, chain, context, state)
        except BaseException as exc:
            state.fail(exc)
        finally:
            _close_input(to_child, state)

    def outbound() -> None:
        context = {"session": session, "direction": "from_command"}
        try:
            lines = _split_lines(_queued_chunks(chunks, state))
            _pump(lines, to_parent, to_child, chain, context, state)
        except BaseException as exc:
            state.fail(exc)
        finally:
            with state.lock:
                state.output_done = True
                state.lock.notify_all()

    reader = threading.Thread(target=_read_output, args=(child.stdout, chunks, state), daemon=True)
    reader.start()
    try:
        threading.Thread(target=inbound, daemon=True).start()
        threading.Thread(target=outbound, daemon=True).start()
        _await_relay(state)
    finally:
        state.stop()
        reader.join(timeout=1)
        if reader.is_alive():
            state.fail(ChainError("stdout reader did not stop"))


def run_wrap(command: list[str], out: str, agent_id: str | None = None) -> int:
    """Run the command with signed stdio; return its exit code."""
    agent_id = agent_id or f"wrap:{Path(command[0]).name}"
    try:
        agent_id.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ChainError("the agent name is not UTF-8; pass another --agent") from exc
    priv = _local_key()
    chain = Chain(Path(out), priv, agent_id)
    try:
        session = uuid4().hex
        code = _relay(command, chain, session)
        chain.append(_END, "asqav:wrap-end", {"session": session, "exit_code": code})
        print(
            f"asqav wrap: {chain.counts[_TOOL_CALL]} tool calls signed, "
            f"{chain.counts[_UNREAD]} unread lines, "
            f"key {local._public_key_material(priv)[1]}, file {out}",
            file=sys.stderr,
        )
        return code
    finally:
        chain.close()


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
    # and the caller compares the link with the receipt before it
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
    run, event, prev = None, _END, local._FIRST_RECEIPT_SEED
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
        prev = local._payload_hash(payload)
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
