"""A blocking detector raises out of every caller, before and after it ran."""

from __future__ import annotations

import asyncio
import importlib
import sys
from functools import partial
from types import ModuleType, SimpleNamespace

import pytest

import asqav
from asqav._detectors import (
    DetectorBlockedError,
    DetectorResult,
    clear_detectors,
    register_detector,
)

from .test_sign_failure_keeps_result import FORMS, decorated, in_session, world

__all__ = ["world"]
PEERS = {
    "haystack": ["haystack"],
    "letta": ["letta_client"],
    "smolagents": ["smolagents"],
    "openai_agents": ["agents", "agents.tracing", "agents.guardrail"],
    "strands": ["strands", "strands.hooks", "strands.hooks.registry"],
    "litellm": ["litellm", "litellm.integrations", "litellm.integrations.custom_logger",
                "litellm.integrations.custom_guardrail"],
}


class Peer(ModuleType):
    """A framework that is not installed: every name is an empty class."""

    __path__: list[str] = []

    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return type(name, (), {})


def component(cls):
    return cls


component.output_types = lambda **_: lambda method: method


def load(monkeypatch, world, name, cls):
    for peer in PEERS.get(name, []):
        monkeypatch.setitem(sys.modules, peer, Peer(peer))
    if name == "haystack":
        sys.modules["haystack"].component = component
    monkeypatch.delitem(sys.modules, f"asqav.extras.{name}", raising=False)
    made = object.__new__(getattr(importlib.import_module(f"asqav.extras.{name}"), cls))
    made._observe, made._agent, made._signatures = False, world.agent, []
    return made


def haystack(mp, world, _body):
    return load(mp, world, "haystack", "AsqavComponent").run("text")["data"]


def smolagents(mp, world, body):
    tool = SimpleNamespace(name="t", forward=body)
    return load(mp, world, "smolagents", "AsqavSmolagentsHook").wrap_tool(tool).forward()


def letta(method, mp, world, body):
    def real(_label, **_kwargs):
        return body()

    blocks = SimpleNamespace(retrieve=real, update=real)
    client = SimpleNamespace(agents=SimpleNamespace(blocks=blocks))
    load(mp, world, "letta", "AsqavLettaHook").wrap_client(client)
    extra = {"value": "v"} if method == "update" else {}
    return getattr(blocks, method)("b", agent_id="a", **extra)


def guardrail(method):
    def call(mp, world, _body):
        made = load(mp, world, "openai_agents", "AsqavGuardrail")
        return asyncio.run(getattr(made, method)("agent", "data"))

    return call


def tracing(method):
    def call(mp, world, _body):
        item = SimpleNamespace(trace_id="t", span_id="s", name="n", span_data=1)
        return getattr(load(mp, world, "openai_agents", "AsqavTracingProcessor"), method)(item)

    return call


def strands(mp, world, _body):
    made = load(mp, world, "strands", "AsqavStrandsHooks")
    made._call_start = made._input_hash = made._algorithm = None
    made._model_name = "m"
    return made._on_after_model_call(SimpleNamespace())


def litellm(mp, world, _body):
    made = load(mp, world, "litellm", "AsqavSigningLogger")
    made._redact, made._adapter = True, load(mp, world, "smolagents", "AsqavSmolagentsHook")
    made._append_index = lambda *_: None
    return made._sign_and_index({"model": "m"}, {}, None, None)


def chat(name, cls):
    def call(_mp, world, body):
        wrapper = getattr(importlib.import_module(f"asqav.extras.{name}"), cls)
        real = SimpleNamespace(create=lambda **_: body())
        args = (world.agent, "n") if name == "openai" else (world.agent,)
        return wrapper(real, *args).create(model="m")

    return call


def spanned(_mp, _world, body):
    with asqav.span("s"):
        return body()


CALLERS = {
    "haystack": (haystack, "pipeline:process", None),
    "smolagents": (smolagents, "tool:end", "tool:error"),
    "smolagents start": (smolagents, "tool:start", "tool:start"),
    "letta read": (partial(letta, "retrieve"), "memory:read.end", "memory:read.error"),
    "letta read start": (partial(letta, "retrieve"), "memory:read", "memory:read"),
    "letta write": (partial(letta, "update"), "memory:write.end", "memory:write.error"),
    "letta write start": (partial(letta, "update"), "memory:write", "memory:write"),
    "guardrail input": (guardrail("run_input_guardrail"), "agent:input", None),
    "guardrail output": (guardrail("run_output_guardrail"), "agent:output", None),
    "trace start": (tracing("on_trace_start"), "trace:start", None),
    "trace end": (tracing("on_trace_end"), "trace:end", None),
    "span start": (tracing("on_span_start"), "span:start", None),
    "span end": (tracing("on_span_end"), "span:end", None),
    "strands": (strands, "strands:model_call", None),
    "litellm": (litellm, "llm:m", None),
    "openai": (chat("openai", "_SignedCompletions"), "openai:chat:m", None),
    "anthropic": (chat("anthropic", "_SignedMessages"), "anthropic:chat:m", None),
    "span": (spanned, "span:s", "span:s"),
    **{
        form: (lambda _m, _w, body, form=form: in_session(form, body), None, "session:error")
        for form in ("session", "async_session")
    },
    **{
        f"{form} {strict}": (
            lambda _m, _w, body, form=form, strict=strict: decorated(form, body, strict=strict),
            "function:result",
            "function:error",
        )
        for form in FORMS
        for strict in (False, True)
    },
}
ROWS = [
    pytest.param(call, action, fails, id=f"{name}{' error' if fails else ''}")
    for name, (call, *actions) in CALLERS.items()
    for fails, action in enumerate(actions)
    if action
]


@pytest.mark.parametrize("call,action,fails", ROWS)
def test_a_blocking_detector_raises(world, monkeypatch, call, action, fails):
    seen, ended = [], []
    monkeypatch.setattr(world.agent, "end_session", lambda status="completed": ended.append(status))

    class Gate:
        name = "gate"

        def inspect(self, action_type, _context):
            seen.append(action_type)
            return DetectorResult(allow=action_type != action)

    def body():
        if fails:
            raise KeyError("own")
        return SimpleNamespace()

    register_detector(Gate())
    raised = None
    try:
        call(monkeypatch, world, body)
    except Exception as exc:
        raised = type(exc)
    assert raised is DetectorBlockedError
    assert seen[-1] == action
    assert ended == (["error"] if action == "session:error" else [])
    # NEGCTL: without the detector the same call keeps the outcome of its body
    clear_detectors()
    if fails:
        with pytest.raises(KeyError):
            call(monkeypatch, world, body)
    else:
        call(monkeypatch, world, body)
