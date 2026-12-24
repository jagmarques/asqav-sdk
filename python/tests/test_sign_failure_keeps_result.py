"""A signing failure after the body never costs the caller its outcome.
Before the body every failure still stops the call."""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

import asqav
from asqav import client, decorators
from asqav._detectors import DetectorResult, clear_detectors, register_detector
from asqav.client import Agent, _agents, _errors, _sign_body, _spans, _transport
from asqav.extras import anthropic, openai
from asqav.extras._base import AsqavAdapter

CASES = json.loads((Path(__file__).parent / "fixtures" / "sign_outcomes.json").read_text())
KINDS = [kind for kind in CASES["failures"] if kind != "detector"]
OUTCOMES = ("function:result", "function:error", "session:error", "span:s", "x:end")
RECEIPT = {
    "signature": "s",
    "signature_id": "i",
    "action_id": "a",
    "timestamp": "t",
    "verification_url": "u",
}
ERRORS = {
    "connection": _errors.AsqavConnectionError("down"),
    "unauthorized": _errors.AuthenticationError("bad key"),
    "server": _errors.APIError("broken", 500),
}


def outcome(call):
    """What the caller gets: the value, or the error's type name and text."""
    try:
        return call()
    except Exception as exc:
        return type(exc).__name__, str(exc)


class World:
    """One agent whose signing of the named action types fails in one way."""

    def __init__(self) -> None:
        self.kind, self.failing, self.tried = None, OUTCOMES, []

    def post(self, _path, body):
        self.tried.append(body["action_type"])
        if self.kind is None or body["action_type"] not in self.failing:
            return RECEIPT
        if self.kind == "malformed":
            return {}
        raise ERRORS[self.kind]

    def fail(self, kind, failing=OUTCOMES):
        self.kind, self.failing = kind, failing
        if kind == "detector":
            register_detector(self)

    name = "gate"

    def inspect(self, action_type, _context):
        return DetectorResult(allow=action_type not in self.failing, detector="gate")

    def signed(self, *types):
        """The attempts seen on the wire; a detector stops its own before it."""
        return [t for t in types if self.kind != "detector" or t not in self.failing]


@pytest.fixture
def world(monkeypatch):
    world = World()
    agent = Agent.__new__(Agent)
    agent.agent_id, agent.name, agent._session_id = "ag", "n", "se"
    world.agent = agent
    monkeypatch.setattr(_transport, "_post", world.post)
    monkeypatch.setattr(_transport, "_api_key", "stub")
    for module in (decorators, _agents, _spans):
        monkeypatch.setattr(module, "get_agent", lambda: agent)
    monkeypatch.setattr(agent, "start_session", lambda: SimpleNamespace(session_id="se"))
    monkeypatch.setattr(agent, "end_session", lambda status="completed": None)
    yield world
    clear_detectors()


def decorated(form, body, **options):
    """Run body under one of the four decorator forms."""
    wrap = asqav.sign if form == "async sign" else getattr(asqav, form)
    wrap = wrap(**options) if options else wrap
    if form in ("sign", "secure"):
        return wrap(body)()

    async def later():
        return body()

    return asyncio.run(wrap(later)())


FORMS = ["sign", "async sign", "secure", "secure_async"]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("form", FORMS)
def test_the_result_is_kept(world, caplog, form, kind):
    world.fail(kind)
    runs = []
    got = outcome(lambda: decorated(form, lambda: runs.append(1) or {"rows": 3}))
    assert (got, runs) == ({"rows": 3}, [1])
    assert world.tried == world.signed("function:call", "function:result")
    assert "function:result is not recorded" in caplog.text
    # NEGCTL: the same failure before the body stops the call
    world.fail(kind, ("function:call",))
    runs.clear()
    got = outcome(lambda: decorated(form, lambda: runs.append(1)))
    assert (type(got), runs) == (tuple, [])


@pytest.mark.parametrize("options", [{}, {"strict": True}])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("form", FORMS)
def test_the_error_of_the_body_is_kept(world, caplog, form, kind, options):
    world.fail(kind)
    own = KeyError("own")

    def body():
        raise own

    assert outcome(lambda: decorated(form, body, **options)) == ("KeyError", "'own'")
    assert world.tried == world.signed("function:call", "function:error")
    assert "function:error is not recorded" in caplog.text


@pytest.mark.parametrize("form", FORMS)
def test_strict_raises_and_holds_the_result(world, form):
    result = {"rows": 3}
    assert outcome(lambda: decorated(form, lambda: result, strict=True)) is result
    world.fail("server")
    seen = []

    def call():
        try:
            return decorated(form, lambda: result, strict=True)
        except asqav.AsqavError as exc:
            seen.append((exc.result is result, exc.action_type, type(exc.__cause__).__name__))
            raise

    message = "the function ran, but function:result is not recorded"
    assert outcome(call) == ("ResultNotSignedError", message)
    assert seen == [(True, "function:result", "APIError")]
    assert world.tried == ["function:call", "function:result"] * 2
    for case in CASES["bytes"]:
        assert _sign_body._digest_result_value(bytes.fromhex(case["hex"])) == case["digest"]


def test_an_error_without_text_is_kept(world, caplog):
    class Mute(Exception):
        def __str__(self):
            raise RuntimeError("no text")

    def body():
        raise Mute

    seen = []
    try:
        decorated("sign", body)
    except Exception as exc:
        seen.append(type(exc).__name__)
    assert seen == ["Mute"]
    assert "function:error is not recorded" in caplog.text


def in_session(form, body):
    if form == "session":
        with asqav.session():
            return body()

    async def run():
        async with asqav.async_session():
            return body()

    return asyncio.run(run())


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("form", ["session", "async_session"])
def test_a_session_keeps_the_outcome(world, caplog, monkeypatch, form, kind):
    ended = []

    def end(status="completed"):
        ended.append(status)
        raise OSError("gone")

    monkeypatch.setattr(world.agent, "end_session", end)
    world.fail(kind)
    assert outcome(lambda: in_session(form, lambda: 7)) == 7
    assert outcome(lambda: in_session(form, lambda: {}["own"])) == ("KeyError", "'own'")
    assert ended == ["completed", "error"]
    assert "session:error is not recorded" in caplog.text
    assert caplog.text.count("the session stays open: gone") == 2


@pytest.mark.parametrize("kind", KINDS)
def test_a_span_keeps_the_outcome(world, caplog, kind):
    def run(body, **attributes):
        with asqav.span("s", attributes):
            return body()

    world.fail(kind)
    assert outcome(lambda: run(lambda: 7)) == 7
    assert outcome(lambda: run(lambda: {}["own"])) == ("KeyError", "'own'")
    assert outcome(lambda: run(lambda: 7, note="cut \ud83d")) == 7
    assert caplog.text.count("was not signed") == 3
    # NEGCTL: a detector block is no signing failure, so the span raises it
    world.fail("detector")
    blocked = outcome(lambda: run(lambda: 7))
    assert isinstance(blocked, tuple) and blocked[0] == "DetectorBlockedError"


def adapter(world):
    made = AsqavAdapter.__new__(AsqavAdapter)
    made._observe, made._agent, made._signatures = False, world.agent, []
    return made


@pytest.mark.parametrize("kind", KINDS)
def test_an_adapter_reports_a_missing_outcome(world, caplog, kind):
    world.fail(kind)
    assert outcome(lambda: adapter(world)._sign_action("x:end", {}, result=1)) is None
    assert "x:end is not recorded" in caplog.text
    # NEGCTL: a detector is no signing failure, so it always raises
    got = outcome(lambda: adapter(world)._sign_action("x:end", {}))
    world.fail("detector")
    for extra in ({}, {"result": 1}):
        blocked = outcome(lambda extra=extra: adapter(world)._sign_action("x:end", {}, **extra))
        assert (blocked and blocked[0]) == "DetectorBlockedError"
    assert got is None


def test_an_adapter_survives_a_failing_end_of_session(world, monkeypatch, caplog):
    def end(_status):
        raise OSError("gone")

    monkeypatch.setattr(world.agent, "end_session", end)
    assert outcome(lambda: adapter(world)._end_session()) is None
    assert "end_session failed: gone" in caplog.text


class Sealed:
    """A response that takes no new attribute."""

    __slots__ = ()


@pytest.mark.parametrize("name", ["openai", "anthropic"])
def test_a_chat_wrapper_warns(world, caplog, name):
    caplog.set_level(logging.WARNING)
    response = Sealed()
    real = SimpleNamespace(create=lambda **_: response)
    wrapped = (
        openai._SignedCompletions(real, world.agent, "n")
        if name == "openai"
        else anthropic._SignedMessages(real, world.agent)
    )
    assert outcome(lambda: wrapped.create(model="m")) is response
    assert "receipt is not attached" in caplog.text
    assert "not recorded" not in caplog.text
    world.fail("server", (f"{name}:chat:m",))
    assert outcome(lambda: wrapped.create(model="m")) is response
    assert f"{name}:chat:m is not recorded: broken" in caplog.text
    for case in CASES["lines"]:
        text = case["unit"] * case["count"]
        line = text[: case["kept"]] + ("..." if case["cut"] else "")
        assert client._errors._one_line(text) == line
