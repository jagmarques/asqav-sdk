"""Relay shutdown must account for errors after a pipe has closed."""

import sys
import threading

import pytest

from asqav import wrap

_CALL = b'{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"read_file"}}\n'


def _run_eof(tmp_path, monkeypatch):
    monkeypatch.setenv("ASQAV_LOCAL_KEY_PATH", str(tmp_path / "key.pem"))
    monkeypatch.setattr(wrap, "_lines", lambda fd: iter([_CALL]))
    path = tmp_path / "chain.json"
    command = [sys.executable, "-c", "import sys; sys.stdin.buffer.read()"]
    error = None
    try:
        code = wrap.run_wrap(command, str(path))
    except wrap.ChainError as exc:
        error = exc
    else:
        assert code == 0
    receipts = wrap.parse_chain(path.read_bytes())["receipts"]
    events = [r["payload"]["context"]["event"] for r in receipts]
    return error, events


@pytest.mark.parametrize("fault", [False, True], ids=["clean", "NEGCTL"])
def test_stdout_close_after_eof(tmp_path, monkeypatch, fault):
    read_output = wrap._read_output
    closed = []

    def read(source, chunks, state):
        original = source.close

        def close():
            original()
            closed.append((state.output_eof, source.closed))
            if fault:
                raise OSError("stdout close failed")

        source.close = close
        read_output(source, chunks, state)

    monkeypatch.setattr(wrap, "_read_output", read)
    error, events = _run_eof(tmp_path, monkeypatch)
    assert events == (["tool_call"] if fault else ["tool_call", "end"])
    assert closed == [(True, True)]
    if fault:
        assert isinstance(error, wrap.ChainError) and str(error.__cause__) == "stdout close failed"
    else:
        assert error is None


def _stdin_shutdown(tmp_path, monkeypatch, fault):
    close, stop = wrap._Port.close, wrap._RelayState.stop
    stopping = threading.Event()
    active = []

    def close_port(port):
        close(port)
        if threading.current_thread() is threading.main_thread():
            return
        if not stopping.wait(timeout=5):
            raise TimeoutError("shutdown did not start")
        if fault:
            raise OSError("stdin close failed")

    def shutdown(state):
        active.append(state.active)
        stopping.set()
        stop(state)

    monkeypatch.setattr(wrap._Port, "close", close_port)
    monkeypatch.setattr(wrap._RelayState, "stop", shutdown)
    error, events = _run_eof(tmp_path, monkeypatch)
    return error, events, active


def test_negctl_shutdown_counts_pending_stdin_close(tmp_path, monkeypatch):
    error, events, active = _stdin_shutdown(tmp_path, monkeypatch, False)
    assert error is None
    assert events == ["tool_call", "end"]
    assert active == [1]


@pytest.mark.parametrize("fault", [False, True], ids=["clean", "NEGCTL"])
def test_stdin_close_during_shutdown(tmp_path, monkeypatch, fault):
    error, events, active = _stdin_shutdown(tmp_path, monkeypatch, fault)
    assert events == (["tool_call"] if fault else ["tool_call", "end"])
    if fault:
        assert active == [1]
        assert isinstance(error, wrap.ChainError) and str(error.__cause__) == "stdin close failed"
    else:
        assert error is None
