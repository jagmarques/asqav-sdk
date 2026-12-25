"""`asqav wrap`: real processes, a stub MCP client and server, no network."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("typer")
pytest.importorskip("cryptography")

SRC = Path(__file__).resolve().parents[1] / "src"
CLI = [sys.executable, "-c", "from asqav.cli import app; app()"]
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

    def cli(self, *args: str, text: str = "", **env: str) -> Done:
        return self.run(*CLI, *args, text=text, **env)

    def run(self, *command: str, text: str = "", **env: str) -> Done:
        try:
            return subprocess.run(
                command, input=text, capture_output=True, text=True, timeout=30,
                env={**self.env, **env},
            )
        except subprocess.TimeoutExpired:
            return Done(command, "hang", "", "")

    def live(self, *server: str) -> subprocess.Popen:
        command = [*CLI, "wrap", "--local", "--out", str(self.out), "--", *(server or self.server)]
        return subprocess.Popen(
            command, env=self.env, text=True, bufsize=1,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )

    def wrap(self, *lines: str, server: list[str] | None = None) -> Done:
        text = "".join(f"{line}\n" for line in lines)
        command = server or self.server
        return self.cli("wrap", "--local", "--out", str(self.out), "--", *command, text=text)

    def verify(self, *args: str, **env: str) -> Done:
        return self.cli("verify", str(self.out), *args, **env)

    def contexts(self) -> list[dict]:
        return [r["payload"]["context"] for r in json.loads(self.out.read_text())["receipts"]]

    def edit(self, change) -> None:
        doc = json.loads(self.out.read_text())
        change(doc["receipts"])
        self.out.write_text(json.dumps(doc))


def ask(live: subprocess.Popen, line: str) -> dict:
    assert live.stdin is not None and live.stdout is not None
    live.stdin.write(line + "\n")
    answer = live.stdout.readline()
    assert answer, "no answer through the wrapper"
    return json.loads(answer)


def ended(live: subprocess.Popen) -> int | str:
    try:
        return live.wait(timeout=20)
    except subprocess.TimeoutExpired:
        live.kill()
        return "hang"


@pytest.fixture
def bench(tmp_path: Path) -> Bench:
    return Bench(tmp_path)


def test_every_call_is_signed_and_the_chain_verifies(bench: Bench) -> None:
    listing = '{"jsonrpc":"2.0","id":0,"method":"tools/list"}'
    calls = [call(n, f"tool_{n}", path="secret-value") for n in range(1, 4)]
    run = bench.wrap(listing, *calls)
    assert run.returncode == 0, run.stderr
    assert [json.loads(line)["id"] for line in run.stdout.splitlines()] == [0, 1, 2, 3]
    assert bench.seen.read_text().splitlines() == [listing, *calls]
    receipts = json.loads(bench.out.read_text())["receipts"]
    names = [r["payload"]["tool_name"] for r in receipts]
    assert names == ["tool_1", "tool_2", "tool_3", "asqav:wrap-end"]
    assert "secret-value" not in bench.out.read_text()
    assert bench.out.stat().st_mode & 0o077 == 0
    checked = bench.verify("--strict")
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
def test_negctl_a_changed_file_is_refused(bench: Bench, change, problem: str) -> None:
    # NEGCTL: the planted bad input must be refused by the code the other tests use
    run = bench.wrap(call(1), call(2), call(3))
    assert run.returncode == 0, run.stderr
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
    with bench.live() as live:
        assert "result" in ask(live, call(1))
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
    assert run.returncode == 0, run.stderr
    assert bench.seen.read_text() == ""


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
    assert [c["event"] for c in bench.contexts()] == ["tool_call", "end"], run.stderr
    assert run.stdout.startswith("refused: ") and "the run has ended" in run.stdout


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
