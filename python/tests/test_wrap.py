"""`asqav wrap`: real processes, a stub MCP client and server, no network."""

from __future__ import annotations

import base64
import contextlib
import io
import json
import os
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pytest

pytest.importorskip("typer")
pytest.importorskip("cryptography")

SRC = Path(__file__).resolve().parents[1] / "src"
CLI = [sys.executable, "-c", "from asqav.cli import app; app()"]
WRAP_FAST = [
    sys.executable,
    "-c",
    (
        "import sys; from asqav.wrap import ChainError, run_wrap\n"
        "try:\n"
        "    sys.exit(run_wrap(sys.argv[3:], sys.argv[1], sys.argv[2] or None))\n"
        "except (ChainError, OSError, ValueError) as exc:\n"
        "    print(f'Error: {exc}', file=sys.stderr)\n"
        "    sys.exit(1)"
    ),
]
NO_NETWORK = """
import socket
def refuse(*args, **kwargs):
    raise OSError("network blocked in tests")
socket.socket.connect = socket.socket.connect_ex = refuse
socket.getaddrinfo = socket.gethostbyname = refuse
"""
SERVER = """
import json, sys
seen = open(sys.argv[1], "a")
for line in sys.stdin:
    seen.write(line)
    seen.flush()
    try:
        message = json.loads(line)
    except (ValueError, RecursionError):
        continue
    for m in message if isinstance(message, list) else [message]:
        if "id" in m:
            print(json.dumps({"jsonrpc": "2.0", "id": m["id"], "result": {}}), flush=True)
sys.exit(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
"""

Done = subprocess.CompletedProcess


def call(number: int, tool: str = "read_file", **arguments: object) -> str:
    params = {"name": tool, "arguments": arguments}
    return json.dumps({"jsonrpc": "2.0", "id": number, "method": "tools/call", "params": params})


@contextlib.contextmanager
def _no_network():
    saved = (
        socket.socket.connect,
        socket.socket.connect_ex,
        socket.getaddrinfo,
        socket.gethostbyname,
    )

    def refuse(*_args, **_kwargs):
        raise OSError("network blocked in tests")

    socket.socket.connect = socket.socket.connect_ex = refuse
    socket.getaddrinfo = socket.gethostbyname = refuse
    try:
        yield
    finally:
        (
            socket.socket.connect,
            socket.socket.connect_ex,
            socket.getaddrinfo,
            socket.gethostbyname,
        ) = saved


@contextlib.contextmanager
def _temp_env(overrides: dict[str, str]):
    saved = {k: os.environ.get(k) for k in overrides}
    os.environ.update(overrides)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class Bench:
    def __init__(self, tmp: Path) -> None:
        self.tmp, self.out, self.seen = tmp, tmp / "t.json", tmp / "seen.txt"
        (tmp / "site").mkdir()
        (tmp / "site" / "sitecustomize.py").write_text(NO_NETWORK)
        (tmp / "server.py").write_text(SERVER)
        self.server = [sys.executable, str(tmp / "server.py"), str(self.seen)]
        self.env = {
            **os.environ,
            "HOME": str(tmp),
            "PYTHONPATH": os.pathsep.join([str(tmp / "site"), str(SRC)]),
            "ASQAV_API_URL": "http://stub.invalid",
            "ASQAV_LOCAL_KEY_PATH": str(tmp / "key.pem"),
        }

    def _in_process_env(self, extra: dict[str, str]) -> dict[str, str]:
        return {
            "HOME": str(self.tmp),
            "ASQAV_API_URL": "http://stub.invalid",
            "ASQAV_LOCAL_KEY_PATH": str(self.tmp / "key.pem"),
            **extra,
        }

    def cli(self, *args: str, text: str = "", use_subprocess: bool = False, **env: str) -> Done:
        if use_subprocess:
            return self.run(*CLI, *args, text=text, **env)
        from asqav.cli import app

        stdout_buf, stderr_buf = io.StringIO(), io.StringIO()
        saved_argv = sys.argv
        code = 0
        raw_in = text.encode("utf-8", errors="surrogateescape")
        with (
            tempfile.TemporaryFile() as in_f,
            tempfile.TemporaryFile() as out_f,
            _temp_env(self._in_process_env(env)),
            _no_network(),
        ):
            in_f.write(raw_in)
            in_f.seek(0)
            saved_fd0, saved_fd1 = os.dup(0), os.dup(1)
            try:
                os.dup2(in_f.fileno(), 0)
                os.dup2(out_f.fileno(), 1)
                sys.argv = ["asqav", *args]
                with (
                    contextlib.redirect_stdout(stdout_buf),
                    contextlib.redirect_stderr(stderr_buf),
                ):
                    app()
            except SystemExit as exc:
                code = exc.code if isinstance(exc.code, int) else (1 if exc.code else 0)
            finally:
                sys.argv = saved_argv
                sys.stdout.flush() if not sys.stdout.closed else None
                os.dup2(saved_fd0, 0)
                os.dup2(saved_fd1, 1)
                os.close(saved_fd0)
                os.close(saved_fd1)
            out_f.seek(0)
            fd_out = out_f.read().decode("utf-8", errors="surrogateescape")
        combined_out = stdout_buf.getvalue() + fd_out
        return Done(["asqav", *args], code, combined_out, stderr_buf.getvalue())

    def run(self, *command: str, text: str = "", **env: str) -> Done:
        try:
            return subprocess.run(
                command, input=text, capture_output=True, text=True, timeout=30,
                env={**self.env, **env},
            )
        except subprocess.TimeoutExpired:
            return Done(command, "hang", "", "")

    def live(self, *server: str) -> subprocess.Popen:
        command = [*WRAP_FAST, str(self.out), "", *(server or self.server)]
        return subprocess.Popen(
            command, env=self.env, text=True, bufsize=1,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )

    def wrap(
        self, *lines: str, server: list[str] | None = None, use_subprocess: bool = False
    ) -> Done:
        text = "".join(f"{line}\n" for line in lines)
        command = server or self.server
        return self.cli(
            "wrap", "--local", "--out", str(self.out), "--", *command,
            text=text, use_subprocess=use_subprocess,
        )

    def verify(self, *args: str, use_subprocess: bool = False, **env: str) -> Done:
        return self.cli("verify", str(self.out), *args, use_subprocess=use_subprocess, **env)

    def contexts(self) -> list[dict]:
        return [r["payload"]["context"] for r in json.loads(self.out.read_text())["receipts"]]

    def edit(self, change) -> None:
        doc = json.loads(self.out.read_text())
        change(doc["receipts"])
        self.out.write_text(json.dumps(doc))


def ask(live: subprocess.Popen, line: str, timeout: float = 10) -> dict:
    assert live.stdin is not None and live.stdout is not None
    live.stdin.write(line + "\n")
    live.stdin.flush()
    deadline = time.monotonic() + timeout
    answer = bytearray()
    while not answer.endswith(b"\n"):
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([live.stdout], [], [], remaining)[0]:
            live.kill()
            live.wait(timeout=5)
            raise TimeoutError("incomplete wrapper response")
        byte = os.read(live.stdout.fileno(), 1)
        assert byte, "no answer through the wrapper"
        answer.extend(byte)
    return json.loads(answer)


def ended(live: subprocess.Popen) -> int | str:
    try:
        return live.wait(timeout=20)
    except subprocess.TimeoutExpired:
        live.kill()
        live.wait(timeout=5)
        return "hang"


def wait_for_file(path: Path, timeout: float = 10) -> None:
    deadline = time.monotonic() + timeout
    while not path.exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert path.exists(), f"timed out waiting for {path.name}"


@pytest.fixture
def bench(tmp_path: Path) -> Bench:
    return Bench(tmp_path)


def test_every_call_is_signed_and_the_chain_verifies(bench: Bench) -> None:
    listing = '{"jsonrpc":"2.0","id":0,"method":"tools/list"}'
    calls = [call(n, f"tool_{n}", path="secret-value") for n in range(1, 4)]
    run = bench.wrap(listing, *calls, use_subprocess=True)
    assert run.returncode == 0, run.stderr
    assert [json.loads(line)["id"] for line in run.stdout.splitlines()] == [0, 1, 2, 3]
    assert bench.seen.read_text().splitlines() == [listing, *calls]
    receipts = json.loads(bench.out.read_text())["receipts"]
    names = [r["payload"]["tool_name"] for r in receipts]
    assert names == ["tool_1", "tool_2", "tool_3", "asqav:wrap-end"]
    assert "secret-value" not in bench.out.read_text()
    assert bench.out.stat().st_mode & 0o077 == 0
    checked = bench.verify("--strict", use_subprocess=True)
    assert checked.returncode == 0, checked.stdout + checked.stderr
    assert checked.stdout.startswith("VALID: 3 tool calls, 4 receipts")


def test_calls_sent_by_the_command_are_signed_too(bench: Bench) -> None:
    client = [sys.executable, "-c", f"print({call(1, 'from_client')!r})"]
    run = bench.wrap(server=client)
    assert run.returncode == 0, run.stderr
    assert bench.contexts()[0]["direction"] == "from_command"
    assert bench.verify("--strict").returncode == 0


@pytest.mark.parametrize(
    "line",
    [
        '{"id":1,"method":"tools\\/call","params":{"name":"x"}}',
        '{"id":1,"method":"tools\\u002fcall","params":{"name":"x"}}',
        '{"id":1,"Method":"tools/call","PARAMS":{"Name":"x"}}',
        '[{"id":0,"method":"ping"},{"id":1,"method":"tools/call","params":{"name":"x"}}]',
        '{"method":"tools/call","params":{"name":"x"}}',
        '{"id":1,"method":"tools/call","params":{"name":"x"}}\r',
    ],
)
def test_other_spellings_of_a_call_are_signed(bench: Bench, line: str) -> None:
    run = bench.wrap(line)
    assert run.returncode == 0, run.stderr
    assert [c["event"] for c in bench.contexts()] == ["tool_call", "end"]


@pytest.mark.parametrize(
    "line",
    [
        '{"id":1,"method":"ping","method":"tools/call","params":{"name":"x"}}',
        '{"id":1,"method":"ping","METHOD":"tools/call","params":{"name":"x"}}',
        '{"id":1,"method":"tools/call","params":{"name":7}}',
        '{"id":1,"method":"tools/call","params":{"name":"x","arguments":NaN}}',
        "[" * 100000 + "{",
        '{"id":1,"method":"ping","params":{"x":\r' + call(9, "hidden") + "\r}}",
        '{"a":\r' + call(9, "hidden") + "\r}",
        "[\r" + call(9) + "\r]",
        "[[" + call(9) + "]]",
        '["x",{"id":1,"method":"ping"}]',
        '{"id":[1],"method":"tools/call","params":{"name":"x"}}',
        '{"id":1.5,"method":"tools/call","params":{"name":"x"}}',
    ],
)
def test_a_line_parsers_disagree_on_is_signed_and_fails_strict(bench: Bench, line: str) -> None:
    run = bench.wrap(call(0), line)
    assert run.returncode == 0, run.stderr
    assert [c["event"] for c in bench.contexts()] == ["tool_call", "unread_line", "end"]
    assert bench.verify().returncode == 0
    strict = bench.verify("--strict")
    assert strict.returncode == 1
    assert "could not be read" in strict.stdout


def test_an_unsigned_call_never_reaches_the_server(bench: Bench) -> None:
    run = bench.wrap(call(1), call(2, "\ud800"), call(3))
    assert run.returncode == 0, run.stderr
    answers = {m["id"]: m for m in map(json.loads, run.stdout.splitlines())}
    assert answers[2]["error"]["code"] == -32001
    assert "result" in answers[1] and "result" in answers[3]
    assert [json.loads(s)["id"] for s in bench.seen.read_text().splitlines()] == [1, 3]
    assert bench.verify("--strict").returncode == 0


def _flip(receipts: list) -> None:
    receipts[1]["payload"]["tool_name"] = "other"


def _reseed(receipts: list) -> None:
    receipts.insert(1, receipts[0])


@pytest.fixture(scope="module")
def _three_call_chain(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    base = Bench(tmp_path_factory.mktemp("three_call"))
    run = base.wrap(call(1), call(2), call(3))
    assert run.returncode == 0, run.stderr
    return base.out, base.tmp / "key.pem"


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        (_flip, "receipt 2:"),
        (lambda r: r.pop(1), "receipt 2: does not follow"),
        (lambda r: r.pop(0), "receipt 1: does not follow"),
        (lambda r: r.reverse(), "receipt 1: does not follow"),
        (_reseed, "receipt 2: does not follow"),
        (lambda r: r.pop(), "no end receipt"),
    ],
)
def test_negctl_a_changed_file_is_refused(
    bench: Bench, _three_call_chain: tuple[Path, Path], change, problem: str
) -> None:
    # NEGCTL: verify the changed file through the same command
    chain_src, key_src = _three_call_chain
    shutil.copy2(chain_src, bench.out)
    shutil.copy2(key_src, bench.tmp / "key.pem")
    bench.edit(change)
    checked = bench.verify("--strict")
    assert checked.returncode == 1
    assert problem in checked.stdout


def test_strict_trusts_only_a_known_key(bench: Bench) -> None:
    run = bench.wrap(call(1))
    assert run.returncode == 0, run.stderr
    key = json.loads(bench.out.read_text())["jwks"]["keys"][0]["public_key"]
    elsewhere = {"ASQAV_LOCAL_KEY_PATH": str(bench.tmp / "absent.pem")}
    unknown = bench.verify("--strict", **elsewhere)
    assert unknown.returncode == 1
    assert "not this machine's" in unknown.stdout
    assert not (bench.tmp / "absent.pem").exists()
    assert bench.verify("--strict", "--public-key", key, **elsewhere).returncode == 0
    assert bench.verify("--public-key", "A" * 43 + "=").returncode == 1


def test_a_run_without_tool_calls_fails_strict(bench: Bench) -> None:
    run = bench.wrap('{"id":1,"method":"ping"}')
    assert run.returncode == 0, run.stderr
    strict = bench.verify("--strict")
    assert strict.returncode == 1
    assert "no tool call" in strict.stdout


def test_a_second_run_continues_the_chain(bench: Bench) -> None:
    for number in (1, 2):
        run = bench.wrap(call(number))
        assert run.returncode == 0, run.stderr
    checked = bench.verify("--strict")
    assert checked.stdout.startswith("VALID: 2 tool calls, 4 receipts")
    bench.edit(_flip)
    before = bench.out.read_bytes()
    assert bench.wrap(call(3)).returncode == 1
    assert bench.out.read_bytes() == before
    assert len(bench.seen.read_text().splitlines()) == 2


def test_exit_code_and_missing_command(bench: Bench) -> None:
    assert bench.wrap(call(1), server=[*bench.server, "7"]).returncode == 7
    missing = bench.wrap(server=[str(bench.tmp / "absent")])
    assert missing.returncode == 127
    assert "cannot start" in missing.stderr
    assert bench.cli("wrap", "--out", str(bench.out), "--", "true").returncode == 2
    assert bench.cli("verify", "sig_1", "--strict").returncode == 2


def test_live_file_is_valid_locked_and_closed_on_sigterm(bench: Bench) -> None:
    code = "import sys; print('{', end='', flush=True); sys.stdin.read()"
    live = subprocess.Popen(
        [sys.executable, "-c", code], env=bench.env, text=True, bufsize=1,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE,
    )
    try:
        assert select.select([live.stdout], [], [], 5)[0]
        with pytest.raises(TimeoutError, match="incomplete wrapper response"):
            ask(live, call(1), timeout=0.25)
        assert live.returncode == -signal.SIGKILL
    finally:
        if live.poll() is None:
            live.kill()
        live.communicate(timeout=5)
    help_text = bench.cli("wrap", "--help")
    assert help_text.returncode == 0, help_text.stderr
    with bench.live() as live:
        reply = ask(live, call(1))
        assert reply.get("result") is not None, reply
        assert [c["event"] for c in bench.contexts()] == ["tool_call"]
        assert bench.verify().returncode == 0
        second = bench.wrap(call(2))
        assert second.returncode == 1
        assert "in use" in second.stderr
        live.send_signal(signal.SIGTERM)
        assert ended(live) == 128 + signal.SIGTERM
    assert bench.verify("--strict").returncode == 0


def test_a_killed_run_stays_visible_after_the_next_run(bench: Bench) -> None:
    with bench.live() as live:
        ask(live, call(1))
        live.kill()
    for number in (2, 3):
        run = bench.wrap(call(number))
        assert run.returncode == 0, run.stderr
    strict = bench.verify("--strict")
    assert strict.returncode == 1
    assert "no end receipt, calls may be missing after receipt 1\n" in strict.stdout
    assert bench.verify().returncode == 0


def test_a_cut_tail_stays_visible_after_the_next_run(bench: Bench) -> None:
    for number in (1, 2):
        run = bench.wrap(call(number), call(number + 10))
        assert run.returncode == 0, run.stderr
    rows = bench.out.read_bytes().split(b"\n")
    bench.out.write_bytes(b"\n".join(rows[:5]).rstrip(b",") + b"\n]}\n")
    assert bench.wrap(call(3)).returncode == 0
    strict = bench.verify("--strict")
    assert strict.returncode == 1
    assert "after receipt 4\n" in strict.stdout


def _swap(path: Path) -> None:
    copy = path.with_suffix(".copy")
    copy.write_bytes(path.read_bytes())
    copy.replace(path)


@pytest.mark.parametrize("damage", [Path.unlink, lambda path: os.truncate(path, 0), _swap])
def test_a_file_changed_while_running_stops_the_calls(bench: Bench, damage) -> None:
    with bench.live() as live:
        assert "result" in ask(live, call(1))
        damage(bench.out)
        assert ask(live, call(2)).get("error", {}).get("code") == -32001
        live.stdin.close()
        assert ended(live) == 1
        assert "tool calls signed, 0 unread" not in live.stderr.read()
    assert len(bench.seen.read_text().splitlines()) == 1


def test_a_relay_that_stops_ends_the_command(bench: Bench) -> None:
    server = "import sys\nfor s in sys.stdin: print('{bad' if 'go' in s else s, flush=True)"
    with bench.live(sys.executable, "-c", server) as live:
        ask(live, '{"id":1,"method":"ping"}')
        bench.out.unlink()
        live.stdin.write('{"id":2,"method":"go"}\n')
        assert ended(live) == 1


def test_a_fault_while_reading_a_line_ends_the_run(bench: Bench) -> None:
    code = (
        "import sys, asqav.wrap as w; w.read_calls = None; "
        "sys.exit(w.run_wrap(sys.argv[2:], sys.argv[1]))"
    )
    run = bench.run(sys.executable, "-c", code, str(bench.out), *bench.server, text=call(1) + "\n")
    assert run.returncode == 1, run.stderr
    assert "relay stopped" in run.stderr
    assert "NoneType" in run.stderr
    assert not bench.seen.exists() or bench.seen.read_text() == ""
    assert bench.out.read_bytes() == b""


@pytest.mark.parametrize("direction", ["to_command", "from_command"])
def test_a_read_error_leaves_a_partial_run(bench: Bench, direction: str) -> None:
    code = """
import os, sys
import asqav.wrap as w
original_read = os.read
def read(fd, size):
    data = original_read(fd, size)
    selected = (fd == 0) == (sys.argv[2] == "to_command")
    if selected and b'"id": 2' in data:
        raise OSError("synthetic read failure")
    return data
os.read = read
sys.exit(w.run_wrap(sys.argv[3:], sys.argv[1]))
"""
    command = [sys.executable, "-c", code, str(bench.out), direction, *bench.server]
    with subprocess.Popen(
        command, env=bench.env, text=True, bufsize=1,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ) as live:
        assert "result" in ask(live, call(1))
        assert bench.out.stat().st_mode & 0o200
        live.stdin.write(call(2) + "\n")
        live.stdin.flush()
        assert ended(live) == 1
        assert "synthetic read failure" in live.stderr.read()
    count = 1 if direction == "to_command" else 2
    assert [c["event"] for c in bench.contexts()] == ["tool_call"] * count
    assert bench.verify().returncode == 0
    strict = bench.verify("--strict")
    assert strict.returncode == 1
    assert "no end receipt" in strict.stdout


def _unknown_curve_key(tmp: Path) -> Path:
    from cryptography.hazmat.primitives import serialization as s
    from cryptography.hazmat.primitives.asymmetric import ec

    # The PKCS8 bytes of a P-256 key, its curve id changed to an unknown one
    key = ec.generate_private_key(ec.SECP256R1())
    form = s.PrivateFormat.PKCS8
    pem = key.private_bytes(s.Encoding.PEM, form, s.NoEncryption()).splitlines()
    der = base64.b64decode(b"".join(pem[1:-1]), validate=True)
    known = bytes.fromhex("06082a8648ce3d030107")
    assert known in der
    body = base64.b64encode(der.replace(known, known[:-1] + b"\x63", 1))
    rows = [body[i:i + 64] for i in range(0, len(body), 64)]
    path = tmp / "curve.pem"
    path.write_bytes(b"\n".join([pem[0], *rows, pem[-1], b""]))
    return path


def test_negctl_a_key_of_an_unknown_curve_is_an_error_not_a_crash(bench: Bench) -> None:
    assert bench.wrap(call(1)).returncode == 0
    env = {"ASQAV_LOCAL_KEY_PATH": str(_unknown_curve_key(bench.tmp))}
    args = ["wrap", "--local", "--out", str(bench.tmp / "new.json"), "--", *bench.server]
    # NEGCTL: the unknown curve may not end in a traceback
    for run in (bench.verify(**env), bench.cli(*args, **env)):
        assert run.returncode == 1, run.stderr
        assert "Traceback" not in run.stderr, run.stderr
        assert run.stderr.startswith("Error: "), run.stderr


@pytest.mark.parametrize("ignore_term", [False, True])
def test_a_parser_fault_after_a_call_leaves_a_partial_run(
    bench: Bench, ignore_term: bool,
) -> None:
    if ignore_term:
        server = bench.tmp / "server.py"
        server.write_text(
            "import signal; signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            + SERVER
        )
    code = """
import sys
import asqav.wrap as w
original_calls = w.read_calls
def read_calls(line):
    if b'"id": 2' in line:
        raise TypeError("synthetic parser failure")
    return original_calls(line)
w.read_calls = read_calls
sys.exit(w.run_wrap(sys.argv[2:], sys.argv[1]))
"""
    command = [sys.executable, "-c", code, str(bench.out), *bench.server]
    with subprocess.Popen(
        command, env=bench.env, text=True, bufsize=1,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ) as live:
        assert "result" in ask(live, call(1))
        live.stdin.write(call(2) + "\n")
        live.stdin.flush()
        assert ended(live) == 1
        assert "synthetic parser failure" in live.stderr.read()
    assert [c["event"] for c in bench.contexts()] == ["tool_call"]
    strict = bench.verify("--strict")
    assert strict.returncode == 1
    assert "no end receipt" in strict.stdout
    assert len(bench.seen.read_text().splitlines()) == 1


_RELAY_CLOCK = """
import threading
from types import SimpleNamespace
import asqav.wrap as w

now = 0.0
checked = None
relay = None
exited = threading.Event()
running = threading.Event()
original_await = w._await_relay
w.time = SimpleNamespace(monotonic=lambda: now)

def observe(state):
    global relay
    relay = state
    wait, poll = state.lock.wait, state.child.poll
    watchdog = threading.current_thread()
    status = None
    def observe_poll():
        nonlocal status
        result = poll()
        if threading.current_thread() is watchdog:
            status = result
        return result
    def observe_wait(timeout=None):
        global checked
        if threading.current_thread() is watchdog and status is None:
            running.set()
        if threading.current_thread() is watchdog and status is not None:
            checked = now
            exited.set()
            state.lock.notify_all()
        return wait(timeout)
    state.child.poll, state.lock.wait = observe_poll, observe_wait
    try:
        original_await(state)
    finally:
        state.child.poll, state.lock.wait = poll, wait
w._await_relay = observe

def advance(seconds):
    global now
    assert exited.wait(5), "watchdog missed child exit"
    with relay.lock:
        now += seconds
        relay.lock.notify_all()
        assert relay.lock.wait_for(lambda: checked == now or relay.error is not None, 5)
"""

_BUSY_OUTPUT = _RELAY_CLOCK + """
import json, os, queue, subprocess, sys, threading, time
from pathlib import Path
import asqav.wrap as w
out, report, mode, line, count = sys.argv[1:6]
count = int(count)
if mode.startswith("portable-"):
    from types import SimpleNamespace
    w.select = SimpleNamespace()
    mode = mode.removeprefix("portable-")
started = now
observed = {
    "startup": started, "full": 0, "chunks": 0, "sent": [], "eof": False,
    "depth": 0, "limit": 0,
    "events": [], "writes": count, "written_bytes": 0,
}
original_popen, original_read = subprocess.Popen, os.read
original_send, original_queue = w._Port.send, queue.Queue
child = None
output_fd = None
writer = None
stop = threading.Event()
saturated = threading.Event()
exit_recorded = threading.Event()
written = threading.Event()
refill = threading.Semaphore(0)
def write_all(fd, data):
    remaining = memoryview(data)
    while remaining:
        written = os.write(fd, remaining)
        observed["written_bytes"] += written
        remaining = remaining[written:]
def produce(fd):
    try:
        write_all(fd, line.encode() * count)
        if mode == "busy":
            written.set()
            while refill.acquire(timeout=15):
                if stop.is_set():
                    break
                write_all(fd, line.encode())
                observed["writes"] += 1
                written.set()
            assert stop.is_set()
    except BrokenPipeError:
        pass
    finally:
        observed["writer_done"] = now
        os.close(fd)
        written.set()
def watch_exit():
    observed["child_code"] = child.wait(timeout=5 if count == 24 else 8)
    observed["child_exit"] = now
    Path(report).with_suffix(".exited").touch()
    exit_recorded.set()
def popen(*args, **kwargs):
    global child, output_fd, writer
    read_fd, write_fd = os.pipe()
    kwargs["stdout"] = write_fd
    try:
        child = original_popen(*args, **kwargs)
    except BaseException:
        os.close(read_fd)
        os.close(write_fd)
        raise
    child.stdout = os.fdopen(read_fd, "rb", buffering=0)
    output_fd = read_fd
    writer = threading.Thread(target=produce, args=(write_fd,))
    writer.start()
    threading.Thread(target=watch_exit).start()
    return child
def read(fd, size):
    data = original_read(fd, min(size, len(line.encode())) if fd == output_fd else size)
    if fd == output_fd:
        observed["chunks"] += bool(data)
        if not data:
            observed["eof"] = True
            observed["eof_at"] = now
    return data
class ObservedQueue(original_queue):
    def __init__(self, *args, **kwargs):
        global output_queue
        super().__init__(*args, **kwargs)
        output_queue = self
    def full(self):
        # The reader asks this while it waits for a free slot
        observed["depth"] = max(observed["depth"], self.qsize())
        observed["limit"] = self.maxsize
        full = super().full()
        observed["full"] += full
        if full:
            saturated.set()
        return full
    def put(self, item, block=True, timeout=None):
        self.full()
        return super().put(item, block, timeout)
def send(self, data):
    if data == line.encode():
        assert exited.wait(5) and exit_recorded.wait(5) and written.wait(5)
        if relay.lookahead > 1 and mode == "busy":
            assert saturated.wait(5)
        with relay.lock:
            def ready():
                if relay.output_eof:
                    return True
                if relay.lookahead > 1:
                    return mode == "busy" and relay.read_started is None
                return relay.read_started is None and output_queue.full()
            assert relay.lock.wait_for(ready, 5)
            advance(0.15625)
        observed["sent"].append(now)
        if mode == "busy" and relay.error is None:
            written.clear()
            refill.release()
            assert written.wait(5)
    return original_send(self, data)
def append(self, event, name, context):
    self.counts[event] += 1
    observed["events"].append({"event": event, "name": name, **context})
w.Chain.append = append
w.subprocess.Popen, w.os.read = popen, read
w.queue.Queue, w._Port.send = ObservedQueue, send
try:
    code = w.run_wrap([sys.executable, "-c", "pass"], out)
except w.ChainError as exc:
    observed["error"] = str(exc)
    print(exc, file=sys.stderr)
    code = 1
finally:
    observed["returned"] = now
    stop.set()
    refill.release()
    if writer is not None:
        writer.join(timeout=2)
        observed["writer_joined"] = not writer.is_alive()
    if child is not None:
        child.wait(timeout=2)
    Path(report).write_text(json.dumps(observed))
sys.exit(code)
"""


def _needs_lookahead(mode: str) -> bool:
    return mode.startswith("portable-") or not (
        (hasattr(select, "poll") and hasattr(select, "POLLHUP"))
        or hasattr(select, "kqueue") or hasattr(select, "epoll")
    )


def _busy_output_run(bench: Bench, mode: str, count: int = 24) -> tuple[Done, dict, str]:
    report = bench.tmp / "busy-output.json"
    line = call(1, "busy_stdout") + "\n"
    if count == 96:
        message = json.loads(line)
        message.pop("jsonrpc")
        message["params"].pop("arguments")
        line = json.dumps(message, separators=(",", ":")).ljust(63) + "\n"
    command = [
        sys.executable, "-c", _BUSY_OUTPUT, str(bench.out), str(report), mode, line, str(count),
    ]
    live = subprocess.Popen(command, env=bench.env, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        wait_for_file(report.with_suffix(".exited"), timeout=4 if count == 24 else 8)
        drain_timeout = 5 if mode.endswith("busy") else max(10, count // 3)
        stdout, stderr = live.communicate(timeout=drain_timeout)
    finally:
        if live.poll() is None:
            live.kill()
        live.communicate(timeout=2)
    observed = json.loads(report.read_text())
    assert observed["child_code"] == 0
    assert observed["child_exit"] >= observed["startup"]
    assert observed["depth"] >= 16
    if mode.endswith("busy") or not _needs_lookahead(mode):
        assert observed["full"] > 0
    assert observed["chunks"] >= 16
    assert observed["writer_joined"]
    assert observed["written_bytes"] >= len(line.encode()) * count
    assert len(observed["sent"]) >= 8
    return Done(command, live.returncode, stdout, stderr), observed, line


@pytest.mark.parametrize("failure", ["missing", "constructor", "register", "observe", "all"])
@pytest.mark.parametrize("closed", [True, False])
def test_missing_poll_keeps_the_writer_deadline(
    monkeypatch: pytest.MonkeyPatch, closed: bool, failure: str
) -> None:
    from types import SimpleNamespace

    from asqav import wrap as w

    now = 0.0
    monkeypatch.setattr(w, "time", SimpleNamespace(monotonic=lambda: now))
    faults: list[str] = []

    def refuse(*_args):
        faults.append(failure)
        if failure == "register":
            raise PermissionError("registration denied")
        raise OSError("poll unavailable")

    def observer():
        register = refuse if failure == "register" else lambda *_args: None
        return SimpleNamespace(register=register, poll=refuse)

    base_select = select
    api = {
        key: getattr(base_select, key)
        for key in dir(base_select)
        if key not in ("poll", "POLLHUP")
    }
    if failure == "all":
        api = {}
    if failure != "missing":
        api.update(
            poll=refuse if failure == "constructor" else observer,
            POLLIN=1,
            POLLHUP=16,
            POLLERR=8,
            POLLNVAL=32,
        )
    monkeypatch.setattr(w, "select", SimpleNamespace(**api))
    reader, writer = os.pipe()
    os.write(writer, b"still queued")
    if closed:
        os.close(writer)
    try:
        with os.fdopen(reader, "rb", buffering=0) as pipe:
            child = SimpleNamespace(
                stdout=pipe, poll=lambda: 0, terminate=lambda: None, wait=lambda timeout: 0
            )
            state = w._RelayState(child)
            state.pause_read(True)
            data = b""
            if closed and not ("kqueue" in api or "epoll" in api):
                queue = w.queue.Queue()
                w._read_output(pipe, queue, state)
                data = b"".join(w._queued_chunks(queue, state))

            def advance(timeout):
                nonlocal now
                now += 0.25
                state.progress()
                if now >= 4:
                    state.output_done = True

            state.lock.wait = advance
            w._await_relay(state)
            outcome = f"outcome {now} {state.error} {data or pipe.read(12)}"
    finally:
        if not closed:
            os.close(writer)
    if failure != "missing":
        assert len(faults) > 0
    if failure == "all":
        assert state.lookahead == 4
    if closed:
        assert outcome.startswith("outcome 4.0 None "), outcome
    else:
        assert outcome.startswith(
            "outcome 3.0 command exited with status 0, but stdout did not reach EOF"
        ), outcome
    if failure == "all" and not closed:
        assert "no hangup probe works" in outcome
    assert outcome.strip().endswith("b'still queued'")


def test_read_ahead_stops_at_byte_limit_and_resumes_in_order(monkeypatch):
    import queue
    import threading
    from types import SimpleNamespace

    from asqav import wrap

    state = wrap._RelayState(SimpleNamespace(stdout=None))
    chunks = queue.Queue(maxsize=wrap._QUEUE_DEPTH * state.lookahead)
    cap = wrap._QUEUE_DEPTH * wrap._READ_SIZE
    size = cap // chunks.maxsize
    payload = bytes(range(256)) * (cap // 256)
    for start in range(0, cap, size):
        assert wrap._queue_output(payload[start:start + size], chunks, state)
    waiting = threading.Event()
    original_wait = state.lock.wait

    def observe(timeout):
        waiting.set()
        return original_wait(timeout)

    monkeypatch.setattr(state.lock, "wait", observe)
    writer = threading.Thread(target=wrap._queue_output, args=(b"!", chunks, state), daemon=True)
    writer.start()
    try:
        assert waiting.wait(2)
        assert writer.is_alive()
        assert state.buffered == cap
        stream = wrap._queued_chunks(chunks, state)
        first = next(stream)
        writer.join(timeout=2)
        assert not writer.is_alive()
        assert state.buffered == cap - len(first) + 1
        second = next(stream)
        chunks.put_nowait(None)
        assert first + second + b"".join(stream) == payload + b"!"
        assert state.buffered == 0
        assert state.tail is None
    finally:
        state.stop()
        writer.join(timeout=2)


@pytest.mark.parametrize("drained", [48, 49, 59])
def test_partial_drain_keeps_byte_wait_off_the_read_clock(monkeypatch, drained):
    import queue
    import threading
    from types import SimpleNamespace

    from asqav import wrap

    now = 0.0
    monkeypatch.setattr(wrap, "time", SimpleNamespace(monotonic=lambda: now))
    child = SimpleNamespace(
        stdout=None, poll=lambda: 0, terminate=lambda: None, wait=lambda timeout: 0
    )
    state = wrap._RelayState(child)
    chunks = queue.Queue(maxsize=wrap._QUEUE_DEPTH * state.lookahead)
    cap = wrap._QUEUE_DEPTH * wrap._READ_SIZE
    size = wrap._READ_SIZE // state.lookahead
    small = b"x" * 64
    for _ in range(chunks.maxsize):
        assert wrap._queue_output(small, chunks, state)
    for offset in range(state.buffered, cap, size):
        assert wrap._queue_output(b"y" * min(size, cap - offset), chunks, state)
    assert state.buffered == cap
    stream = wrap._queued_chunks(chunks, state)
    for _ in range(48):
        assert next(stream) == small
    waiting = threading.Event()
    real_wait = state.lock.wait
    writer = threading.Thread(
        target=wrap._queue_output, args=(b"z" * size, chunks, state), daemon=True
    )
    ticks = iter([0.125, 1.125, 2.875, 3.0])

    def advance(timeout):
        nonlocal now
        if threading.current_thread() is writer:
            waiting.set()
            return real_wait(timeout)
        now = next(ticks)
        if now == 0.125:
            for _ in range(drained - 48):
                assert next(stream) == small
        assert cap - state.buffered == drained * len(small) < size
        assert writer.is_alive()
        state.progress()

    monkeypatch.setattr(state.lock, "wait", advance)
    writer.start()
    try:
        assert waiting.wait(2)
        wrap._await_relay(state)
        assert now == 3.0, str(state.error)
        assert state.read_clock() == 0
        assert "3 seconds while reading or waiting on backlog" in str(state.error)
    finally:
        state.stop()
        writer.join(timeout=2)
    assert not writer.is_alive()


@pytest.mark.parametrize(("backlog", "limit"), [(False, 1), (True, 3)])
def test_missing_eof_deadline_begins_at_child_exit(monkeypatch, backlog, limit):
    from types import SimpleNamespace

    from asqav import wrap

    now = 0.0
    monkeypatch.setattr(wrap, "time", SimpleNamespace(monotonic=lambda: now))
    child = SimpleNamespace(
        stdout=None, poll=lambda: None if now == 0 else 7,
        terminate=lambda: None, wait=lambda timeout: 7,
    )
    state = wrap._RelayState(child)
    state.pause_read(backlog)
    waits = []
    ticks = iter([20, 20 + limit - 0.01, 20 + limit])

    def advance(timeout):
        nonlocal now
        waits.append(now)
        now = next(ticks)

    monkeypatch.setattr(state.lock, "wait", advance)
    wrap._await_relay(state)
    assert waits == [0, 20, 20 + limit - 0.01]
    assert now == 20 + limit
    assert isinstance(state.error, wrap.ChainError)
    assert f"status 7, but stdout did not reach EOF within {limit} second" in str(state.error)


@pytest.mark.parametrize("mode", ["busy", "portable-busy"])
def test_busy_inherited_stdout_full_queue_fails_closed(bench: Bench, mode: str) -> None:
    count = 72 if _needs_lookahead(mode) else 24
    run, observed, _ = _busy_output_run(bench, mode, count)
    assert observed["limit"] == (64 if _needs_lookahead(mode) else 16)
    sent = observed["sent"]
    assert sent[-1] - sent[0] > 1
    assert any(observed["child_exit"] < at < observed["returned"] for at in sent)
    assert "3 seconds while reading or waiting on backlog" in observed["error"]
    assert run.returncode == 1, run.stderr
    assert not observed["eof"]
    assert observed["writer_done"] >= observed["returned"]
    assert observed["writes"] > count
    assert "stdout did not reach EOF" in observed["error"]
    assert "end" not in [c["event"] for c in observed["events"]]


@pytest.mark.parametrize(("mode", "count"), [
    ("eof", 24), ("eof", 48), ("portable-eof", 48), ("portable-eof", 96),
])
def test_full_queue_prompt_eof_allows_finite_slow_drain(
    bench: Bench, mode: str, count: int
) -> None:
    run, observed, line = _busy_output_run(bench, mode, count)
    assert run.returncode == 0, run.stderr
    elapsed = observed["returned"] - observed["child_exit"]
    assert elapsed > 3, observed
    assert observed["writer_done"] <= observed["eof_at"]
    assert observed["eof"]
    eof_elapsed = observed["eof_at"] - observed["child_exit"]
    assert observed["eof_at"] < observed["sent"][-1]
    if _needs_lookahead(mode):
        assert observed["limit"] == 64
        if count > observed["limit"]:
            assert observed["full"] > 0
        assert eof_elapsed < 3, observed
    else:
        assert observed["limit"] == 16
        if count == 48:
            assert eof_elapsed > 3, observed
    assert observed["written_bytes"] == len(line.encode()) * count
    if count == 96:
        assert observed["written_bytes"] == 96 * 64
    assert observed["chunks"] == count
    assert len(observed["sent"]) == count
    assert run.stdout == line * count
    contexts = observed["events"]
    assert [c["event"] for c in contexts] == ["tool_call"] * count + ["end"]
    assert contexts[-1]["exit_code"] == 0


def test_child_exit_completes_with_parent_stdin_open(bench: Bench) -> None:
    code = f"print({call(1, 'from_child')!r}, flush=True)"
    with bench.live(sys.executable, "-c", code) as live:
        assert ended(live) == 0
    assert [c["event"] for c in bench.contexts()] == ["tool_call", "end"]
    assert bench.verify("--strict").returncode == 0


@pytest.mark.parametrize("exit_code", [0, 7])
def test_inherited_stdout_without_eof_fails_closed(bench: Bench, exit_code: int) -> None:
    case = bench.tmp
    (case / "holder.py").write_text(_QUIET_READER_HOLDER)
    live = bench.live(sys.executable, "-c", _QUIET_READER_CHILD,
                      str(case), str(exit_code), call(1, "before_exit"))
    try:
        wait_for_file(case / "holder-ready.json")
        assert live.wait(timeout=5) == 1
        assert not (case / "release").exists()
        assert not (case / "holder-done.json").exists()
        stdout, stderr = live.communicate(timeout=2)
    finally:
        (case / "release").touch()
        if live.poll() is None:
            live.kill()
        live.communicate(timeout=2)
        _quiet_reader_finished(case)
    assert stdout.strip() == call(1, "before_exit")
    assert f"command exited with status {exit_code}" in stderr
    assert "stdout did not reach EOF" in stderr
    assert "output may be incomplete" in stderr
    assert [c["event"] for c in bench.contexts()] == ["tool_call"]
    assert "no end receipt" in bench.verify("--strict").stdout


@pytest.mark.parametrize("exit_code", [0, 7])
def test_inherited_stdout_eof_drains_a_slow_command(bench: Bench, exit_code: int) -> None:
    report = _quiet_reader_run(bench, exit_code, "tail", True)
    assert report["code"] == exit_code, report
    assert report["child_exit"] >= 1.25
    assert report["child_exit"] < report["released_at"] <= report["returned"]
    assert not report["before_release"]["released"]
    assert report["at_return"]["released"]
    assert [c["request_id"] for c in bench.contexts()[:-1]] == ["1", "2"]
    assert [c["event"] for c in bench.contexts()] == ["tool_call", "tool_call", "end"]
    assert bench.contexts()[-1]["exit_code"] == exit_code
    assert bench.verify("--strict").returncode == 0


def test_stdout_eof_closes_child_stdin_with_parent_still_open(bench: Bench) -> None:
    server = (
        "import os, sys; "
        f"print({call(1)!r}, flush=True); "
        "os.close(1); sys.stdin.read(); sys.exit(7)"
    )
    live = bench.live(sys.executable, "-c", server)
    try:
        assert live.wait(timeout=8) == 7
        stdout, stderr = live.communicate(timeout=1)
    finally:
        if live.poll() is None:
            live.kill()
        live.communicate(timeout=2)
    assert stdout.strip() == call(1), stderr
    assert [c["event"] for c in bench.contexts()] == ["tool_call", "end"]
    assert bench.contexts()[-1]["exit_code"] == 7


@pytest.mark.parametrize("escalate", [True, False], ids=["kill", "negctl-release"])
def test_a_read_fault_reaps_a_command_ignoring_sigterm(bench: Bench, escalate: bool) -> None:
    pid_file = bench.tmp / "child.pid"
    status = bench.tmp / "reaped"
    server = (
        "import os, signal, sys; from pathlib import Path; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        "signal.signal(signal.SIGUSR1, lambda *_: sys.exit(0)); "
        f"Path({str(pid_file)!r}).write_text(str(os.getpid())); "
        "print(os.getpid(), flush=True); signal.pause()"
    )
    code = """
import os, signal, sys
from pathlib import Path
import asqav.wrap as w
original_read, original_reap = os.read, w._reap_child
def read(fd, size):
    data = original_read(fd, size)
    if fd != 0 and data:
        raise OSError("read failure with live child")
    return data
def reap(state):
    result = original_reap(state)
    Path(sys.argv[2]).write_text(str(result))
    return result
if sys.argv[3] == "release":
    w.subprocess.Popen.kill = lambda self: self.send_signal(signal.SIGUSR1)
os.read, w._reap_child = read, reap
sys.exit(w.run_wrap(sys.argv[4:], sys.argv[1]))
"""
    live = subprocess.Popen(
        [sys.executable, "-c", code, str(bench.out), str(status),
         "kill" if escalate else "release", sys.executable, "-c", server],
        env=bench.env, text=True, stdin=subprocess.PIPE, start_new_session=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        _stdout, stderr = live.communicate(timeout=8)
        assert live.returncode == 1, stderr
        assert "read failure with live child" in stderr
        assert "command termination did not complete" not in stderr
        assert bench.out.read_bytes() == b""
        reaped = int(status.read_text())
        if escalate:
            assert reaped == -signal.SIGKILL
        else:
            assert reaped == 0
            assert reaped != -signal.SIGKILL
        with pytest.raises(ProcessLookupError):
            os.kill(int(pid_file.read_text()), 0)
    finally:
        try:
            os.killpg(live.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        live.communicate(timeout=2)


def test_large_duplex_messages_do_not_block_each_other(bench: Bench) -> None:
    server = bench.tmp / "duplex.py"
    server.write_text(
        "import sys\n"
        "for _ in range(64): print('x' * 8192, flush=True)\n"
        "for line in sys.stdin:\n"
        "    print('{\"id\": 1, \"result\": {}}', flush=True)\n"
    )
    run = bench.wrap(
        call(1, payload="y" * 262144), server=[sys.executable, str(server)],
    )
    assert run.returncode == 0, run.stderr
    lines = run.stdout.splitlines()
    assert lines[:64] == ["x" * 8192] * 64
    assert json.loads(lines[64]) == {"id": 1, "result": {}}
    assert [c["event"] for c in bench.contexts()] == ["tool_call", "end"]
    assert bench.verify("--strict").returncode == 0


def test_a_refusal_write_error_is_never_a_clean_child_exit(monkeypatch) -> None:
    from types import SimpleNamespace

    from asqav import wrap

    def broken(_data: bytes) -> None:
        raise BrokenPipeError("refusal was not delivered")

    child = SimpleNamespace(
        stdout=None, poll=lambda: 0, terminate=lambda: None, wait=lambda timeout: 0,
    )
    state = wrap._RelayState(child)
    port = SimpleNamespace(send=broken)
    monkeypatch.setattr(wrap, "_sign_line", lambda *_args: [1])
    assert state.begin()
    wrap._pump_line(b"x", port, port, None, {"direction": "to_command"}, state)
    assert isinstance(state.error, BrokenPipeError)
    assert state.active == 0


@pytest.mark.parametrize("inherited_stdout", [False, True])
def test_a_parser_fault_is_not_lost_at_child_exit(
    bench: Bench, inherited_stdout: bool,
) -> None:
    case = bench.tmp
    (case / "holder.py").write_text(_QUIET_READER_HOLDER)
    server = """
import subprocess, sys
from pathlib import Path
case = Path(sys.argv[1])
if sys.argv[2] == "hold":
    subprocess.Popen([sys.executable, str(case / "holder.py"), str(case)],
                     stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
sys.stdin.readline()
print('{"id": 1, "result": {}}', flush=True)
assert sys.stdin.readline().strip() == "exit"
"""
    code = _RELAY_CLOCK + """
import os, sys
from pathlib import Path
case = Path(sys.argv[2])
original_calls, original_init = w.read_calls, w._RelayState.__init__
def initialize(self, child):
    global command, process
    original_init(self, child)
    process = child
    command = os.dup(child.stdin.fileno())
def read_calls(line):
    if b'"id": 2' in line:
        os.write(command, b"exit\\n")
        os.close(command)
        assert process.wait(timeout=5) == 0
        assert not (case / "release").exists()
        assert not (case / "holder-done.json").exists()
        (case / "exit-observed").touch()
        raise TypeError("parser failed during child exit")
    return original_calls(line)
w.read_calls, w._RelayState.__init__ = read_calls, initialize
sys.exit(w.run_wrap(sys.argv[3:], sys.argv[1]))
"""
    command = [
        sys.executable, "-c", code, str(bench.out), str(case),
        sys.executable, "-c", server, str(case), "hold" if inherited_stdout else "close",
    ]
    live = subprocess.Popen(
        command, env=bench.env, text=True, bufsize=1,
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        assert "result" in ask(live, call(1))
        if inherited_stdout:
            wait_for_file(case / "holder-ready.json")
        live.stdin.write(call(2) + "\n")
        live.stdin.flush()
        assert live.wait(timeout=8) == 1
        assert (case / "exit-observed").exists()
        assert "parser failed during child exit" in live.stderr.read()
        if inherited_stdout:
            assert not (case / "release").exists()
            assert not (case / "holder-done.json").exists()
    finally:
        (case / "release").touch()
        if live.poll() is None:
            live.kill()
        live.communicate(timeout=2)
        if inherited_stdout:
            _quiet_reader_finished(case)
    assert [c["event"] for c in bench.contexts()] == ["tool_call"]
    strict = bench.verify("--strict")
    assert strict.returncode == 1
    assert "no end receipt" in strict.stdout


def test_nothing_is_signed_after_the_end_receipt(bench: Bench) -> None:
    code = """
import sys
from pathlib import Path
from asqav.wrap import Chain, _local_key
chain = Chain(Path(sys.argv[1]), _local_key(), "a")
for event in ("tool_call", "end", "tool_call"):
    try:
        chain.append(event, "x", {"session": "s"})
    except OSError as exc:
        print("refused:", exc)
"""
    run = bench.run(sys.executable, "-c", code, str(bench.out))
    assert run.returncode == 0, run.stderr
    assert [c["event"] for c in bench.contexts()] == ["tool_call", "end"], run.stderr
    assert run.stdout.startswith("refused: ") and "the run has ended" in run.stdout


def test_batch_refusal_keeps_the_signed_prefix(bench: Bench) -> None:
    batch = f"[{call(1)}, {call(2, chr(0xD800))}]"
    run = bench.wrap(batch)
    replies = [json.loads(line) for line in run.stdout.splitlines()]
    assert [(r["id"], r["error"]["code"]) for r in replies] == [(1, -32001), (2, -32001)]
    assert not bench.seen.read_bytes()
    receipts = json.loads(bench.out.read_text())["receipts"]
    assert [r["payload"]["tool_name"] for r in receipts] == ["read_file", "asqav:wrap-end"]
    assert receipts[0]["payload"]["context"]["request_id"] == "1"


def test_a_full_disk_refuses_the_call_and_keeps_the_file(bench: Bench) -> None:
    pytest.importorskip("resource")
    assert bench.wrap(call(1)).returncode == 0
    limit = bench.out.stat().st_size + 100
    code = (
        "import resource, sys; from asqav.cli import app; "
        f"resource.setrlimit(resource.RLIMIT_FSIZE, ({limit}, {limit})); app()"
    )
    args = ["wrap", "--local", "--out", str(bench.out), "--", *bench.server]
    before = bench.out.read_bytes()
    run = bench.run(sys.executable, "-c", code, *args, text=call(2) + "\n" + call(3) + "\n")
    assert run.returncode == 1
    assert [json.loads(s)["error"]["code"] for s in run.stdout.splitlines()] == [-32001] * 2
    assert "File too large" in run.stderr and "during the run" not in run.stderr
    assert bench.out.read_bytes() == before


def test_another_key_or_a_bad_agent_name_does_not_start(bench: Bench) -> None:
    args = ["wrap", "--local", "--out", str(bench.out)]
    bad = bench.cli(*args, "--agent", "a\udcff", "--", *bench.server, text=call(1) + "\n")
    assert bad.returncode == 1
    assert "agent name" in bad.stderr
    assert not bench.out.exists()
    assert bench.wrap(call(1)).returncode == 0
    before = bench.out.read_bytes()
    other = {"ASQAV_LOCAL_KEY_PATH": str(bench.tmp / "other.pem")}
    assert bench.cli(*args, "--", *bench.server, text=call(2) + "\n", **other).returncode == 1
    assert bench.out.read_bytes() == before
    assert bench.verify(**other).stdout.startswith("VALID, KEY NOT TRUSTED: 1 tool calls")


@pytest.mark.parametrize(
    ("command", "claims"),
    [
        (
            "wrap",
            [
                "Sign the MCP tool calls of one stdio server",
                "newline-delimited stdio only",
                "signed as unread",
                "tool name and request id in clear",
                "no policy was checked",
                "not that it ran",
                "the whole batch is refused",
                "its own file",
                "can read the key",
            ],
        ),
        (
            "verify",
            ["without an end receipt", "cut back to an earlier end", "whoever holds the key"],
        ),
    ],
)
def test_help_and_readme_state_the_limits(bench: Bench, command: str, claims: list[str]) -> None:
    shown = bench.cli(command, "--help", COLUMNS="200", NO_COLOR="1", TERM="dumb").stdout
    shown = " ".join(shown.replace("\u2502", " ").split())
    readme = " ".join((SRC.parent / "README.md").read_text(encoding="utf-8").split())
    for claim in claims:
        assert claim in shown
        assert claim in readme


_SLOW_DRAIN = _RELAY_CLOCK + """
import json, sys, time
from pathlib import Path
import asqav.wrap as w
out, ready, report, mode = map(Path, sys.argv[1:5])
original_init = w._RelayState.__init__
original_sign = w._sign_line
original_send = w._Port.send
original_read = w.os.read
state = None
stdout_fd = None
observed = {"eof": False, "read_bytes": 0, "read_newlines": 0}
def initialize(self, child):
    global state, stdout_fd
    original_init(self, child)
    state, stdout_fd = self, child.stdout.fileno()
    observed["initialized"] = now
w._RelayState.__init__ = initialize
def read(fd, size):
    data = original_read(fd, size)
    if fd == stdout_fd:
        observed["read_bytes"] += len(data)
        observed["read_newlines"] += data.count(b"\\n")
        if not data:
            observed["eof"] = True
    return data
w.os.read = read
def slow():
    state.child.wait(timeout=5)
    observed["status"] = state.child.returncode
    observed["exit_observed"] = now
    observed["started"] = now
    observed["bytes_before_slow"] = observed["read_bytes"]
    observed["newlines_before_slow"] = observed["read_newlines"]
    observed["eof_before_slow"] = observed["eof"]
    ready.touch()
    advance(1.5)
    assert relay.error is None
    observed["elapsed"] = now - observed["started"]
def sign(chain, line, context):
    if str(mode) == "sign" and context["direction"] == "from_command":
        slow()
    return original_sign(chain, line, context)
def send(self, data):
    if str(mode) == "forward" and b'"id": 1' in data:
        slow()
    return original_send(self, data)
w._sign_line, w._Port.send = sign, send
try:
    code = w.run_wrap(sys.argv[5:], str(out))
finally:
    report.write_text(json.dumps(observed))
sys.exit(code)
"""


def _slow_drain_run(bench: Bench, mode: str, payload: str, exit_code: int) -> Done:
    ready, report = bench.tmp / "slow-started", bench.tmp / "drain-report.json"
    server = (
        "import os, sys; "
        f"os.write(1, {payload.encode()!r}); sys.exit({exit_code})"
    )
    command = [
        sys.executable, "-c", _SLOW_DRAIN, str(bench.out), str(ready),
        str(report), mode, sys.executable, "-c", server,
    ]
    live = subprocess.Popen(command, env=bench.env, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        wait_for_file(ready, timeout=8)
        stdout, stderr = live.communicate(timeout=6)
    finally:
        if live.poll() is None:
            live.kill()
        live.communicate(timeout=2)
    assert report.exists()
    observed = json.loads(report.read_text())
    assert observed["status"] == exit_code
    assert observed["elapsed"] > 1.25
    assert observed["initialized"] <= observed["exit_observed"] <= observed["started"]
    if mode == "sign":
        assert observed["eof_before_slow"] is True
    else:
        assert observed["bytes_before_slow"] == len(payload.encode())
        assert observed["newlines_before_slow"] >= 2
    if live.returncode == exit_code:
        assert observed["eof"] is True
    return Done(command, live.returncode, stdout, stderr)


@pytest.mark.parametrize("exit_code", [0, 7])
def test_eof_tail_survives_slow_post_exit_signing(bench: Bench, exit_code: int) -> None:
    payload = call(1, "unterminated_tail")
    run = _slow_drain_run(bench, "sign", payload, exit_code)
    assert run.returncode == exit_code, run.stderr
    assert run.stdout == payload
    assert [c["event"] for c in bench.contexts()] == ["tool_call", "end"]
    assert bench.contexts()[-1]["exit_code"] == exit_code
    assert bench.verify("--strict").returncode == 0


@pytest.mark.parametrize("exit_code", [0, 7])
def test_buffered_lines_survive_slow_post_exit_forwarding(bench: Bench, exit_code: int) -> None:
    payload = "\n".join(call(n, f"buffered_{n}") for n in (1, 2, 3))
    run = _slow_drain_run(bench, "forward", payload, exit_code)
    assert run.returncode == exit_code, run.stderr
    assert run.stdout == payload
    contexts = bench.contexts()
    assert [c["event"] for c in contexts] == ["tool_call"] * 3 + ["end"]
    assert [c["request_id"] for c in contexts[:-1]] == ["1", "2", "3"]
    assert contexts[-1]["exit_code"] == exit_code
    assert bench.verify("--strict").returncode == 0


_BLOCKED_CLEANUP = """
import json, os, sys, threading, time
from pathlib import Path
import asqav.wrap as w
out, blocked, returned, release, report = map(Path, sys.argv[1:6])
original_dup, original_close, original_write = os.dup, os.close, w._write_all
tracked = {"fd": None, "closes": 0, "writer_done": False}
closed = threading.Event()
def dup(fd):
    if fd == 1:
        tracked["fd"] = os.open(os.devnull, os.O_WRONLY)
        return tracked["fd"]
    return original_dup(fd)
def close(fd):
    if fd == tracked["fd"]:
        tracked["closes"] += 1
        tracked["closed_after_write"] = tracked["writer_done"]
    result = original_close(fd)
    if fd == tracked["fd"]:
        closed.set()
    return result
def write(fd, data):
    if fd == tracked["fd"]:
        tracked["blocked_started"] = time.monotonic()
        blocked.touch()
        deadline = time.monotonic() + 12
        while not release.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not release.exists():
            raise TimeoutError("bounded synthetic output hold expired")
        original_write(fd, data)
        tracked["writer_done"] = True
        return
    return original_write(fd, data)
os.dup, os.close, w._write_all = dup, close, write
started = time.monotonic()
try:
    w.run_wrap(sys.argv[6:], str(out))
except w.ChainError as exc:
    tracked["error"] = str(exc)
tracked["relay_started"] = started
tracked["relay_returned"] = time.monotonic()
tracked["cleanup_elapsed"] = tracked["relay_returned"] - tracked["blocked_started"]
tracked["closed_before_release"] = tracked["closes"]
returned.touch()
closed.wait(timeout=6)
tracked["fd_open"] = True
try:
    os.fstat(tracked["fd"])
except OSError:
    tracked["fd_open"] = False
report.write_text(json.dumps(tracked))
"""


def test_blocked_output_cleanup_closes_duplicate_after_writer(bench: Bench) -> None:
    blocked, returned = bench.tmp / "output-blocked", bench.tmp / "relay-returned"
    release, report = bench.tmp / "release-output", bench.tmp / "cleanup-report.json"
    server = f"print({call(1, 'blocked_output')!r}, flush=True)"
    command = [
        sys.executable, "-c", _BLOCKED_CLEANUP, str(bench.out), str(blocked),
        str(returned), str(release), str(report), sys.executable, "-c", server,
    ]
    live = subprocess.Popen(command, env=bench.env, stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        wait_for_file(blocked, timeout=8)
        wait_for_file(returned, timeout=8)
        release.touch()
        stdout, stderr = live.communicate(timeout=8)
    finally:
        release.touch()
        if live.poll() is None:
            live.kill()
        live.communicate(timeout=2)
    assert live.returncode == 0, stderr
    assert stdout == ""
    observed = json.loads(report.read_text())
    assert "error" in observed
    assert observed["relay_started"] <= observed["blocked_started"]
    assert observed["cleanup_elapsed"] > 3
    assert observed["closed_before_release"] == 0
    assert observed["closes"] == 1
    assert observed["closed_after_write"] is True
    assert observed["fd_open"] is False
    assert [c["event"] for c in bench.contexts()] == ["tool_call"]
    assert "no end receipt" in bench.verify("--strict").stdout


_DUPLICATE_CLEANUP = """
import json, os, signal, sys
from pathlib import Path
import asqav.wrap as w
out, report = map(Path, sys.argv[1:3])
original_dup, original_close, original_calls = os.dup, os.close, w.read_calls
tracked = {"fd": None, "closes": 0}
def dup(fd):
    if fd == 1:
        tracked["fd"] = os.open(os.devnull, os.O_WRONLY)
        return tracked["fd"]
    return original_dup(fd)
def close(fd):
    if fd == tracked["fd"]:
        tracked["closes"] += 1
    return original_close(fd)
def calls(line):
    if sys.argv[3] == "fault":
        raise TypeError("synthetic cleanup parser failure")
    return original_calls(line)
os.dup, os.close, w.read_calls = dup, close, calls
previous = signal.getsignal(signal.SIGTERM)
mode = sys.argv[3]
if mode in ("read", "write", "zero"):
    init, read, write = w._RelayState.__init__, os.read, os.write
    source = None
    def initialize(self, child):
        global source, process
        init(self, child)
        process, source = child, child.stdout.fileno()
    def read_output(fd, size):
        if fd == source and mode == "read":
            tracked["child_status"] = process.wait(timeout=5)
            raise OSError("synthetic read failure")
        return read(fd, size)
    def write_output(fd, data):
        if fd == tracked["fd"] and "child_status" not in tracked:
            tracked["child_status"] = process.wait(timeout=5)
            if mode == "zero":
                return 0
            raise OSError("synthetic write failure")
        return write(fd, data)
    w._RelayState.__init__, os.read, os.write = initialize, read_output, write_output
if sys.argv[3] == "startup":
    def fail(_thread):
        raise RuntimeError("synthetic reader startup failure")
    w.threading.Thread.start = fail
try:
    tracked["status"] = w.run_wrap(sys.argv[4:], str(out))
except w.ChainError as exc:
    tracked["error"] = str(exc)
tracked["restored"] = signal.getsignal(signal.SIGTERM) is previous
tracked["fd_open"] = True
try:
    os.fstat(tracked["fd"])
except OSError:
    tracked["fd_open"] = False
report.write_text(json.dumps(tracked))
"""


@pytest.mark.parametrize("mode", ["normal", "fault", "startup", "read", "write", "zero"])
def test_duplicate_stdout_closes_on_normal_and_exceptional_exit(bench: Bench, mode: str) -> None:
    report = bench.tmp / "duplicate-report.json"
    code = 0 if mode in ("read", "write", "zero") else 7
    server = f"print({call(1, 'cleanup')!r}, flush=True); __import__('sys').exit({code})"
    run = bench.run(
        sys.executable, "-c", _DUPLICATE_CLEANUP, str(bench.out), str(report),
        mode, sys.executable, "-c", server,
    )
    assert run.returncode == 0, run.stderr
    observed = json.loads(report.read_text())
    assert isinstance(observed["fd"], int)
    assert observed["closes"] == 1
    assert observed["fd_open"] is False
    if mode == "normal":
        assert observed["status"] == 7
        assert [c["event"] for c in bench.contexts()] == ["tool_call", "end"]
        assert bench.verify("--strict").returncode == 0
    elif code == 0:
        assert observed["child_status"] == 0
        assert "status" not in observed
        cause = "write made no progress" if mode == "zero" else f"synthetic {mode} failure"
        assert cause in observed["error"]
        if mode == "read":
            assert bench.out.read_bytes() == b""
        else:
            assert [c["event"] for c in bench.contexts()] == ["tool_call"]
            assert "no end receipt" in bench.verify("--strict").stdout
    else:
        cause = "reader startup" if mode == "startup" else "cleanup parser"
        assert f"synthetic {cause} failure" in observed["error"]
        assert bench.out.read_bytes() == b""
    assert observed["restored"]


_R5_MULTI_APPEND = _RELAY_CLOCK + """
import json, sys, time
from pathlib import Path
import asqav.wrap as w
out, ready, report = map(Path, sys.argv[1:4])
mode = sys.argv[4]
original_init = w._RelayState.__init__
original_append = w.Chain.append
original_fail = w._RelayState.fail
state = None
events = []
def release_after_failure():
    global now
    with state.lock:
        assert state.stopped
        now += 0.5
def record(phase, **fields):
    events.append({"phase": phase, "at": now, **fields})
def initialize(self, child):
    global state
    original_init(self, child)
    state = self
def fail(self, error):
    record("fail", error=str(error), progress=self.output_progress)
    return original_fail(self, error)
def append(self, event, name, context):
    if event == "tool_call":
        status = state.child.wait(timeout=5)
        with state.lock:
            assert state.lock.wait_for(lambda: state.output_eof, timeout=5)
            eof = state.output_eof
        assert exited.wait(5)
        record("start", event=event, request_id=context["request_id"],
               status=status, eof=eof, progress=state.output_progress)
        ready.touch()
        if mode == "progress":
            advance(1)
            assert state.error is None
        else:
            advance(3.5)
            assert state.error is not None
            release_after_failure()
    else:
        record("start", event=event)
    original_append(self, event, name, context)
    record("commit", event=event)
w._RelayState.__init__ = initialize
w._RelayState.fail = fail
w.Chain.append = append
try:
    code = w.run_wrap(sys.argv[5:], str(out))
except w.ChainError as exc:
    record("error", error=str(exc))
    code = 1
finally:
    record("return")
    report.write_text(json.dumps(events))
sys.exit(code)
"""


def _r5_multicall_payload(shape: str) -> tuple[bytes, list[str]]:
    import hashlib

    calls = [call(n, f"multi_{n}") for n in range(1, 5)]
    if shape == "array":
        payload = ("[" + ",".join(calls) + "]").encode()
        lines = [payload] * 4
    else:
        payload = "\n".join(calls).encode()
        lines = payload.splitlines(keepends=True)
    digests = [f"sha256:{hashlib.sha256(line).hexdigest()}" for line in lines]
    return payload, digests


def _r5_multicall_run(
    bench: Bench, payload: bytes, exit_code: int, mode: str,
) -> tuple[Done, list[dict]]:
    ready, report = bench.tmp / "append-ready", bench.tmp / "append-events.json"
    server = (
        "import os, sys; "
        f"os.write(1, {payload!r}); sys.exit({exit_code})"
    )
    command = [
        sys.executable, "-c", _R5_MULTI_APPEND, str(bench.out), str(ready),
        str(report), mode, sys.executable, "-c", server,
    ]
    live = subprocess.Popen(
        command, env=bench.env, stdin=subprocess.PIPE,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    try:
        wait_for_file(ready, timeout=20)
        stdout, stderr = live.communicate(timeout=9)
        assert report.exists()
    finally:
        if live.poll() is None:
            live.kill()
        live.communicate(timeout=2)
    result = Done(command, live.returncode, stdout, stderr)
    return result, json.loads(report.read_text())


def _r5_assert_post_eof_appends(events: list[dict], exit_code: int) -> None:
    starts = [e for e in events if e["phase"] == "start" and e["event"] == "tool_call"]
    assert [e["request_id"] for e in starts] == ["1", "2", "3", "4"]
    assert [e["status"] for e in starts] == [exit_code] * 4
    assert all(e["eof"] is True for e in starts)


@pytest.mark.parametrize("exit_code", [0, 7])
@pytest.mark.parametrize("shape", ["array", "lines"])
def test_multicall_post_eof_drain_tracks_each_signed_append(
    bench: Bench, exit_code: int, shape: str,
) -> None:
    payload, digests = _r5_multicall_payload(shape)
    run, events = _r5_multicall_run(bench, payload, exit_code, "progress")
    assert run.returncode == exit_code, run.stderr
    assert run.stdout == payload
    _r5_assert_post_eof_appends(events, exit_code)
    assert [e["phase"] for e in events] == ["start", "commit"] * 5 + ["return"]
    assert [e["event"] for e in events[:-1]] == ["tool_call"] * 8 + ["end"] * 2
    for start, commit in zip(events[0:8:2], events[1:8:2]):
        assert start["progress"] == start["at"]
        assert commit["at"] - start["at"] == 1
    assert events[7]["at"] - events[0]["at"] == 4
    assert [e["progress"] for e in events[0:8:2]] == [0, 1, 2, 3]
    contexts = bench.contexts()
    assert [c["event"] for c in contexts] == ["tool_call"] * 4 + ["end"]
    assert [c["request_id"] for c in contexts[:-1]] == ["1", "2", "3", "4"]
    assert [c["message_digest"] for c in contexts[:-1]] == digests
    assert [c["direction"] for c in contexts[:-1]] == ["from_command"] * 4
    receipts = json.loads(bench.out.read_text())["receipts"]
    assert [r["payload"]["tool_name"] for r in receipts[:-1]] == [
        "multi_1", "multi_2", "multi_3", "multi_4",
    ]
    assert contexts[-1]["exit_code"] == exit_code
    strict = bench.verify("--strict")
    assert strict.returncode == 0, strict.stdout + strict.stderr
    assert strict.stdout.startswith("VALID: 4 tool calls, 5 receipts")


def test_multicall_post_eof_genuine_no_progress_still_fails(bench: Bench) -> None:
    payload, digests = _r5_multicall_payload("array")
    run, events = _r5_multicall_run(bench, payload, 0, "stalled")
    assert run.returncode == 1
    assert run.stdout == b""
    starts = [e for e in events if e["phase"] == "start"]
    assert len(starts) == 1
    assert starts[0]["event"] == "tool_call"
    assert starts[0]["request_id"] == "1"
    assert starts[0]["status"] == 0
    assert starts[0]["eof"] is True
    failures = [e for e in events if e["phase"] == "fail"]
    assert failures
    assert "stalled" in failures[0]["error"]
    commits = [e for e in events if e["phase"] == "commit"]
    assert len(commits) == 1
    assert commits[0]["event"] == "tool_call"
    assert failures[0]["at"] - failures[0]["progress"] >= 3
    assert starts[0]["at"] < failures[0]["at"] < commits[0]["at"]
    assert commits[0]["at"] - starts[0]["at"] == 4
    assert [e["phase"] for e in events[:3]] == ["start", "fail", "commit"]
    assert events[-1]["phase"] == "return"
    contexts = bench.contexts()
    assert [c["event"] for c in contexts] == ["tool_call"]
    assert [c["request_id"] for c in contexts] == ["1"]
    assert [c["message_digest"] for c in contexts] == digests[:1]
    assert [c["direction"] for c in contexts] == ["from_command"]
    receipts = json.loads(bench.out.read_text())["receipts"]
    assert [r["payload"]["tool_name"] for r in receipts] == ["multi_1"]
    strict = bench.verify("--strict")
    assert strict.returncode == 1
    assert "no end receipt" in strict.stdout




_QUIET_READER_HOLDER = r"""
import json, os, sys, time
from pathlib import Path
case = Path(sys.argv[1])
(case / "holder-ready.json").write_text(json.dumps({"pid": os.getpid()}))
limit = time.monotonic() + 20
while not (case / "release").exists() and time.monotonic() < limit:
    time.sleep(0.01)
reason = "release" if (case / "release").exists() else "deadline"
if len(sys.argv) > 2 and reason == "release":
    sys.stdout.write(sys.argv[2])
    sys.stdout.flush()
os.close(1)
done = case / "holder-done.tmp"
done.write_text(json.dumps({"reason": reason}))
done.replace(case / "holder-done.json")
"""

_QUIET_READER_CHILD = r"""
import subprocess, sys, time
from pathlib import Path
case = Path(sys.argv[1])
tail = sys.argv[4:]
if tail:
    assert sys.stdin.readline().strip() == "go"
subprocess.Popen([sys.executable, str(case / "holder.py"), str(case), *tail],
                 stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
limit = time.monotonic() + 5
while not (case / "holder-ready.json").exists() and time.monotonic() < limit:
    time.sleep(0.01)
if not (case / "holder-ready.json").exists():
    sys.exit(91)
line = sys.argv[3]
if line:
    print(line, flush=True)
sys.exit(int(sys.argv[2]))
"""

_QUIET_READER_RUNNER = _RELAY_CLOCK + """
import json, sys, threading, time
from pathlib import Path
import asqav.wrap as w

case, out = Path(sys.argv[1]), sys.argv[2]
status, timing, line, *tail = sys.argv[3:]
report, states, readers = {}, [], []
created = threading.Event()
forwarded = threading.Event()
original_send = w._Port.send
def send(self, data):
    original_send(self, data)
    with states[0].lock:
        forwarded.set()
        states[0].lock.notify_all()
w._Port.send = send
original_state, original_reader = w._RelayState, w._read_output


def save(name, value):
    (case / name).write_text(json.dumps(value, sort_keys=True))


def snapshot():
    reader = readers[0] if readers else None
    if reader is not None:
        reader.join(0)
    return {"at": now, "source_closed": states[0].child.stdout.closed,
            "reader_seen": reader is not None,
            "reader_joined": reader is not None and not reader.is_alive(),
            "released": (case / "release").exists(),
            "holder_done": (case / "holder-done.json").exists()}


class ObservedState(original_state):
    def __init__(self, child):
        super().__init__(child)
        states.append(self)
        if tail:
            self.release_command = w.os.dup(child.stdin.fileno())
        created.set()


def read_output(*args):
    readers.append(threading.current_thread())
    return original_reader(*args)


def observe_exit():
    global now
    try:
        if not created.wait(8):
            raise AssertionError("relay state startup timeout")
        child = states[0].child
        if tail:
            assert running.wait(5)
            with states[0].lock:
                assert child.poll() is None
                now += 1.25
                w.os.write(states[0].release_command, b"go\\n")
                w.os.close(states[0].release_command)
        assert exited.wait(5)
        report["child_exit"] = now
        report["child_status"] = child.poll()
        save("child-exit.json", {"at": report["child_exit"]})
        if timing in ("early", "tail"):
            advance(0.25)
            report["before_release"] = snapshot()
            report["released_at"] = now
            (case / "release").touch()
        else:
            with relay.lock:
                assert relay.lock.wait_for(
                    lambda: (not line or forwarded.is_set()) and relay.read_started is not None, 5
                )
                advance(1.25)
    except BaseException as error:
        report["observer_error"] = repr(error)


def run():
    global now
    w._RelayState, w._read_output = ObservedState, read_output
    watcher = threading.Thread(target=observe_exit, daemon=True)
    watcher.start()
    try:
        command = [sys.executable, str(case / "child.py"), str(case), status, line, *tail]
        try:
            report["code"] = w.run_wrap(command, out)
        except w.ChainError as error:
            report["error"] = str(error)
            report["code"] = 1
        report["returned"] = now
        report["at_return"] = snapshot()
        save("relay-return.json", report["at_return"])
        if timing == "late":
            now += 0.5
            report["at_grace"] = snapshot()
            report["released_at"] = now
            (case / "release").touch()
    finally:
        (case / "release").touch()
        watcher.join(2)
        report["observer_joined"] = not watcher.is_alive()
        w._RelayState, w._read_output = original_state, original_reader
        save("reader-result.json", report)
    return report["code"]


sys.exit(run())
"""


def _quiet_reader_finished(case: Path) -> None:
    wait_for_file(case / "holder-done.json", timeout=3)
    done = json.loads((case / "holder-done.json").read_text())
    assert done["reason"] == "release", done
    pid = json.loads((case / "holder-ready.json").read_text())["pid"]
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(0.01)
    pytest.fail(f"quiet holder {pid} survived release")


def _quiet_reader_run(bench: Bench, status: int, timing: str, signed: bool):
    case = bench.tmp
    for name, source in (("holder.py", _QUIET_READER_HOLDER),
                         ("child.py", _QUIET_READER_CHILD),
                         ("reader.py", _QUIET_READER_RUNNER)):
        (case / name).write_text(source)
    line = call(1, "quiet_reader") if signed else ""
    tail = []
    if timing == "tail":
        line = call(1, "before_exit")
        tail = [call(2, "tail")]
    command = [sys.executable, str(case / "reader.py"), str(case), str(bench.out),
               str(status), timing, line, *tail]
    live = subprocess.Popen(command, env=bench.env, text=True,
                            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, start_new_session=True)
    try:
        wait_for_file(case / "child-exit.json", timeout=8)
        wait_for_file(case / "relay-return.json", timeout=6)
        stdout, stderr = live.communicate(timeout=2)
    finally:
        (case / "release").touch()
        try:
            if live.poll() is None:
                live.kill()
            live.communicate(timeout=2)
            _quiet_reader_finished(case)
        finally:
            try:
                os.killpg(live.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    report = json.loads((case / "reader-result.json").read_text())
    assert "observer_error" not in report, report
    assert report["observer_joined"], report
    assert report["child_status"] == status, report
    assert live.returncode == report["code"], (stderr, report)
    expected = (line + "\n" if signed else "") + "".join(tail)
    assert stdout == expected, (stdout, stderr, report)
    return report


def _quiet_reader_closed(snapshot: dict) -> None:
    assert snapshot["reader_seen"], snapshot
    assert snapshot["reader_joined"], snapshot
    assert snapshot["source_closed"], snapshot


def _quiet_reader_receipts(bench: Bench, signed: bool, early: bool, status: int) -> None:
    raw = bench.out.read_bytes()
    if not early and not signed:
        assert raw == b""
    receipts = json.loads(raw)["receipts"] if raw else []
    contexts = [receipt["payload"]["context"] for receipt in receipts]
    expected = (["tool_call"] if signed else []) + (["end"] if early else [])
    assert [context["event"] for context in contexts] == expected
    if signed:
        _quiet_reader_signed(receipts[0], contexts[0])
    if early:
        assert contexts[-1]["exit_code"] == status
    _quiet_reader_verify(bench, signed, early)


def _quiet_reader_signed(receipt: dict, context: dict) -> None:
    assert receipt["payload"]["tool_name"] == "quiet_reader"
    assert context["direction"] == "from_command"
    assert context["request_id"] == "1"


def _quiet_reader_verify(bench: Bench, signed: bool, early: bool) -> None:
    strict = bench.verify("--strict")
    if early and signed:
        assert strict.returncode == 0, strict.stdout + strict.stderr
    elif early:
        assert strict.returncode == 1, strict.stdout + strict.stderr
        assert "no tool call was recorded" in strict.stdout
    elif signed:
        assert strict.returncode == 1, strict.stdout + strict.stderr
        assert "no end receipt" in strict.stdout
    else:
        assert strict.returncode == 1, strict.stdout + strict.stderr
        assert "not a readable chain file" in strict.stdout + strict.stderr


@pytest.mark.parametrize("status", [0, 7])
@pytest.mark.parametrize("signed", [False, True], ids=["silent", "one-signed-line"])
def test_quiet_reader_early_eof_joins_and_closes(
    bench: Bench, status: int, signed: bool,
) -> None:
    report = _quiet_reader_run(bench, status, "early", signed)
    assert report["code"] == status, report
    assert "error" not in report, report
    assert report["released_at"] - report["child_exit"] >= 0.25, report
    assert report["returned"] >= report["released_at"], report
    assert report["at_return"]["released"], report
    assert not report["before_release"]["released"], report
    assert not report["before_release"]["holder_done"], report
    _quiet_reader_closed(report["at_return"])
    _quiet_reader_receipts(bench, signed, True, status)


@pytest.mark.parametrize("status", [0, 7])
@pytest.mark.parametrize("signed", [False, True], ids=["silent", "one-signed-line"])
def test_quiet_reader_late_eof_joins_and_closes_before_release(
    bench: Bench, status: int, signed: bool,
) -> None:
    report = _quiet_reader_run(bench, status, "late", signed)
    assert report["code"] == 1, report
    assert "stdout did not reach EOF" in report["error"], report
    assert report["child_exit"] <= report["returned"], report
    assert report["at_grace"]["at"] - report["returned"] >= 0.30, report
    assert report["released_at"] >= report["at_grace"]["at"], report
    for name in ("at_return", "at_grace"):
        assert not report[name]["released"], report
        assert not report[name]["holder_done"], report
        _quiet_reader_closed(report[name])
    _quiet_reader_receipts(bench, signed, False, status)


def test_wrap_uses_queue_seed_key_and_payload_hash(bench, monkeypatch):
    from asqav import local, wrap

    monkeypatch.setenv("HOME", str(bench.tmp))
    monkeypatch.setenv("ASQAV_LOCAL_KEY_PATH", "~/key.pem")
    monkeypatch.setattr(local, "_FIRST_RECEIPT_SEED", "1" * 64)
    assert wrap.local_public_key() is None
    assert not (bench.tmp / "key.pem").exists()
    queue = local.LocalQueue(queue_dir=str(bench.tmp / "queue"))
    queue.enqueue("fixture", "read", {"test": 1})
    item, = queue.list_pending()
    assert wrap.local_public_key() == item["jwks"]["keys"][0]["public_key"]
    assert (bench.tmp / "key.pem").is_file()
    monkeypatch.setattr(wrap, "_relay", lambda *_: 0)
    assert wrap.run_wrap(["fixture"], str(bench.out)) == 0
    doc = wrap.parse_chain(bench.out.read_bytes())
    payload = doc["receipts"][0]["payload"]
    assert payload["previousReceiptHash"] == local._FIRST_RECEIPT_SEED
    assert wrap.verify_chain(doc)["problems"] == []
    pending = {"agent_id": "fixture", "receipt": doc["receipts"][0]}
    monkeypatch.setattr(queue, "list_pending", lambda: [pending])
    assert queue._latest_receipt_hash("fixture") == local._payload_hash(payload)
    if wrap.fcntl is None:
        return
    assert wrap.run_wrap(["fixture"], str(bench.out)) == 0
    resumed = wrap.parse_chain(bench.out.read_bytes())
    linked = resumed["receipts"][1]["payload"]["previousReceiptHash"]
    assert linked == queue._latest_receipt_hash("fixture")


@pytest.mark.parametrize("fail_first", [False, True])
def test_same_path_reopens_after_relay_returns_or_raises(bench, monkeypatch, fail_first):
    from asqav import wrap

    monkeypatch.setenv("ASQAV_LOCAL_KEY_PATH", bench.env["ASQAV_LOCAL_KEY_PATH"])
    descriptors = []

    def relay(command, chain, session):
        descriptors.append(chain._fd)
        if fail_first and len(descriptors) == 1:
            raise wrap.ChainError("relay fault")
        return 0

    monkeypatch.setattr(wrap, "_relay", relay)
    if fail_first:
        with pytest.raises(wrap.ChainError, match="relay fault"):
            wrap.run_wrap(["fixture"], str(bench.out))
    else:
        assert wrap.run_wrap(["fixture"], str(bench.out)) == 0
    with pytest.raises(OSError) as closed:
        os.fstat(descriptors[0])
    import errno

    assert closed.value.errno == errno.EBADF
    if wrap.fcntl is not None:
        assert wrap.run_wrap(["fixture"], str(bench.out)) == 0
        with pytest.raises(OSError) as second:
            os.fstat(descriptors[1])
        assert second.value.errno == errno.EBADF


@pytest.mark.parametrize("mode", ["symlink", "malformed", "traversal", "directory"])
def test_verify_invalid_local_key_is_controlled(bench, mode):
    result = bench.wrap(call(1))
    assert result.returncode == 0, result.stderr
    bad = bench.tmp / "invalid.pem"
    if mode == "symlink":
        bad.symlink_to(bench.tmp / "key.pem")
    elif mode == "malformed":
        bad.write_text("invalid PEM")
    elif mode == "traversal":
        bad = bench.tmp / "site" / ".." / "key.pem"
    else:
        bad.mkdir()
    result = bench.verify("--strict", ASQAV_LOCAL_KEY_PATH=str(bad))
    assert result.returncode == 1
    assert "Error: " in result.stderr
    assert "Traceback" not in result.stderr
    assert "cannot load local signing key" in result.stderr
