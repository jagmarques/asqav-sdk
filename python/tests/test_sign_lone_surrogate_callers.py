"""Every signing call refuses text cut inside a character and sends nothing.
A caller whose tool has already run still gets its own result or error."""

from __future__ import annotations

import asyncio
import io
import json
import logging
from functools import partial
from types import SimpleNamespace

import pytest
import typer

import asqav
from asqav import async_client, cli_hook, decorators
from asqav.client import Agent, _agents, _transport
from asqav.counterparty import ACKNOWLEDGMENT_RECEIPT_TYPE, CounterpartyBinding
from asqav.extras import anthropic, openai
from asqav.extras._base import AsqavAdapter
from asqav.extras.crewai import AsqavGuardrailProvider
from asqav.local import LocalQueue

from ._security_helpers import caught
from .test_detector_block_raises import load
from .test_sign_failure_keeps_result import RECEIPT, outcome

LONE = "cut \ud83d"


def said(where: str) -> str:
    return (
        f"action not recorded: {where} holds a lone surrogate (a character cut in half), "
        "which has no UTF-8 form; no receipt was made. Cut text between whole characters."
    )


@pytest.fixture
def sent(monkeypatch):
    bodies = []

    async def async_post(_path, body):
        bodies.append(body)
        return RECEIPT

    monkeypatch.setattr(_transport, "_post", lambda _p, body: bodies.append(body) or RECEIPT)
    monkeypatch.setattr(async_client, "_async_post", async_post)
    monkeypatch.setattr(_transport, "_api_key", "stub")
    return bodies


def _agent(cls):
    agent = cls.__new__(cls)
    agent.agent_id, agent.name, agent._session_id = "ag", "n", None
    return agent


@pytest.fixture
def agent(sent, monkeypatch):
    agent = _agent(Agent)
    monkeypatch.setattr(decorators, "get_agent", lambda: agent)
    monkeypatch.setattr(_agents, "get_agent", lambda: agent)
    return agent


def types(sent):
    return [body["action_type"] for body in sent]


CASES = [
    ("result", {"result": LONE}),
    ("result", {"result": {"rows": [LONE]}}),
    ("result", {"result": {"o": SimpleNamespace(text=LONE), LONE: 1}}),
    ("context", {"context": {"note": LONE}}),
    ("context", {"context": {LONE: (1,)}}),
]


@pytest.mark.parametrize(("where", "kwargs"), CASES)
def test_sign_refuses_and_sends_nothing(agent, sent, where, kwargs):
    refused = ("UnsignableTextError", said(where))
    assert outcome(lambda: agent.sign("a:b", **kwargs)) == refused
    other = _agent(async_client.AsyncAgent)
    assert outcome(lambda: asyncio.run(other.sign("a:b", **kwargs))) == refused
    assert sent == []
    assert issubclass(asqav.UnsignableTextError, (asqav.AsqavError, ValueError))
    # NEGCTL: whole characters are signed
    agent.sign("a:b", {"note": "\U0001f600"}, result="\U0001f600")
    assert types(sent) == ["a:b"]


@pytest.mark.parametrize(
    "fields", [{"receipt_ref": LONE}, {"transport_label": LONE}, {"terms": {"rows": [LONE]}}]
)
def test_sign_refuses_the_text_of_a_binding_object(agent, sent, fields):
    def acknowledge(**given):
        binding = CounterpartyBinding(**{"envelope_hash": "h", "receipt_ref": "r", **given})
        return agent.sign(
            "a:b", {}, receipt_type=ACKNOWLEDGMENT_RECEIPT_TYPE, counterparty_binding=binding
        )

    refused = ("UnsignableTextError", said("counterparty_binding"))
    assert (outcome(lambda: acknowledge(**fields)), sent) == (refused, [])
    # NEGCTL: a binding of whole characters is sent
    acknowledge(receipt_ref="\U0001f600")
    assert [body["counterparty_binding"]["receipt_ref"] for body in sent] == ["\U0001f600"]


@pytest.mark.parametrize("mode", ["hash-only", "full-payload"])
@pytest.mark.parametrize(
    ("where", "cut"),
    [
        ("action_type", {"action_type": LONE}),
        ("context", {"action_type": "t", "context": {"note": LONE}}),
    ],
)
def test_a_batch_with_one_cut_action_sends_nothing(agent, sent, monkeypatch, mode, where, cut):
    monkeypatch.setattr(_transport, "_mode", mode)
    error = caught(lambda: agent.sign_batch([{"action_type": "whole"}, cut]))
    assert isinstance(error, asqav.UnsignableTextError) and str(error) == said(where)
    assert sent == []


def test_local_queue_refuses(tmp_path):
    queue = LocalQueue(str(tmp_path))
    refused = outcome(lambda: queue.enqueue("ag", "a:b", {"note": LONE}))
    assert refused == ("UnsignableTextError", said("context"))
    assert list(tmp_path.glob("*.json")) == []


def _awaited(decorator):
    def decorate(func):
        async def body():
            return func()

        return lambda: asyncio.run(decorator(body)())

    return decorate


wrappers = pytest.mark.parametrize(
    "decorate",
    [asqav.sign, _awaited(asqav.sign), asqav.secure, _awaited(asqav.secure_async)],
    ids=["sign", "sign-async", "secure", "secure_async"],
)


@wrappers
@pytest.mark.parametrize("value", [LONE, {"rows": [("a", [LONE])]}])
def test_decorated_function_keeps_its_result(agent, sent, caplog, decorate, value):
    agent._session_id = "s"
    with caplog.at_level(logging.WARNING, "asqav"):
        assert outcome(decorate(lambda: value)) is value
    assert types(sent) == ["function:call"]
    assert [said("result") in r.getMessage() for r in caplog.records] == [True]


@wrappers
def test_decorated_function_keeps_its_own_error(agent, sent, caplog, decorate):
    def fails():
        raise LookupError(LONE)

    agent._session_id = "s"
    with caplog.at_level(logging.WARNING, "asqav"):
        assert outcome(decorate(fails)) == ("LookupError", LONE)
    assert types(sent) == ["function:call"]
    assert ["action not recorded" in r.getMessage() for r in caplog.records] == [True]

    def fails_whole():
        raise LookupError("whole")

    # NEGCTL: whole outcomes are signed
    sent.clear()
    assert decorate(lambda: "whole")() == "whole"
    assert outcome(decorate(fails_whole)) == ("LookupError", "whole")
    assert types(sent) == ["function:call", "function:result", "function:call", "function:error"]


def test_session_keeps_the_body_error_and_ends(agent, monkeypatch):
    ended = []
    monkeypatch.setattr(agent, "start_session", lambda: SimpleNamespace(session_id="s"))
    monkeypatch.setattr(agent, "end_session", lambda status: ended.append(status))

    def body():
        with decorators.session():
            raise LookupError(LONE)

    async def async_body():
        async with decorators.async_session():
            raise LookupError(LONE)

    assert outcome(body) == ("LookupError", LONE)
    assert outcome(lambda: asyncio.run(async_body())) == ("LookupError", LONE)
    assert ended == ["error", "error"]


class _Response:
    model = "m"
    id = "i"

    def __str__(self):
        return LONE


def test_extras_return_the_response_and_warn(agent, sent, caplog):
    adapter = AsqavAdapter.__new__(AsqavAdapter)
    adapter._observe, adapter._agent, adapter._signatures = False, agent, []
    response = _Response()
    inner = SimpleNamespace(create=lambda **_kw: response)
    with caplog.at_level(logging.WARNING, "asqav"):
        assert outcome(lambda: adapter._sign_action("t:end", {}, result=LONE)) is None
        assert openai._SignedCompletions(inner, agent, "n").create(model="m") is response
        assert anthropic._SignedMessages(inner, agent).create(model="m") is response
    assert [said("result") in r.getMessage() for r in caplog.records] == [True] * 3
    assert sent == []


@pytest.mark.parametrize(
    "call", [("search", {LONE: 1}), (LONE, {"q": 1})], ids=["argument-name", "tool-name"]
)
def test_crewai_gives_no_allow_for_a_call_it_cannot_record(agent, sent, monkeypatch, call):
    cleared = SimpleNamespace(cleared=True, explanation="ok")
    monkeypatch.setattr(agent, "preflight", lambda _action: cleared)
    provider = AsqavGuardrailProvider.__new__(AsqavGuardrailProvider)
    provider._observe, provider._agent, provider._signatures = False, agent, []

    def evaluate(tool_name, tool_input):
        request = SimpleNamespace(tool_name=tool_name, tool_input=tool_input)
        return outcome(lambda: provider.evaluate(request))

    assert evaluate(*call) == ("UnsignableTextError", said("context"))
    assert sent == []
    # NEGCTL: whole characters are signed and allowed
    assert evaluate("search", {"\U0001f600": 1})["verdict"] == "allow"
    assert types(sent) == ["tool:call"]


def _tool(made, text, ran):
    tool = SimpleNamespace(name="t", forward=ran.append)
    made("smolagents", "AsqavSmolagentsHook").wrap_tool(tool).forward(text)


def _memory(method, made, text, ran):
    def real(label, **_kwargs):
        ran.append(label)

    blocks = SimpleNamespace(retrieve=real, update=real)
    client = SimpleNamespace(agents=SimpleNamespace(blocks=blocks))
    made("letta", "AsqavLettaHook").wrap_client(client)
    if method == "update":
        blocks.update("b", agent_id="a", value=text)
    else:
        blocks.retrieve(text, agent_id="a")


def _guarded(made, text, ran):
    guard = made("openai_agents", "AsqavGuardrail")
    if asyncio.run(guard.run_input_guardrail(SimpleNamespace(name=text), "data")).passed:
        ran.append(text)


def _traced(method, made, text, ran):
    item = SimpleNamespace(trace_id=text, span_id="s", name="n", span_data=1)
    getattr(made("openai_agents", "AsqavTracingProcessor"), method)(item)
    ran.append(text)


BEFORE = {
    "smolagents": _tool,
    "letta-read": partial(_memory, "retrieve"),
    "letta-write": partial(_memory, "update"),
    "guardrail-input": _guarded,
    "trace-start": partial(_traced, "on_trace_start"),
    "span-start": partial(_traced, "on_span_start"),
}


@pytest.mark.parametrize("call", list(BEFORE.values()), ids=list(BEFORE))
def test_an_adapter_does_not_start_work_it_cannot_record(agent, sent, monkeypatch, call):
    made, ran = partial(load, monkeypatch, SimpleNamespace(agent=agent)), []
    assert outcome(lambda: call(made, LONE, ran)) == ("UnsignableTextError", said("context"))
    assert (ran, sent) == ([], [])
    # NEGCTL: whole characters are signed and the work runs
    call(made, "\U0001f600", ran)
    assert (len(ran), bool(sent)) == (1, True)


def _event(monkeypatch, **fields):
    event = {"tool_name": "Bash", "tool_input": {}, "tool_use_id": "u", **fields}
    monkeypatch.setattr("sys.stdin", io.StringIO(json.dumps(event)))
    monkeypatch.setenv("ASQAV_API_KEY", "stub")
    monkeypatch.setenv("ASQAV_AGENT_ID", "ag")


def test_posttool_hook_proceeds_and_says_so(monkeypatch, capsys):
    _event(monkeypatch, tool_response={"stdout": LONE})
    options = {"bind_result": True, "clear_context": False, "dry_run": False}
    assert outcome(lambda: cli_hook.hook_posttool(**options)) is None
    assert f"proceeding unsigned: {said('tool_response')}" in capsys.readouterr().err


def test_pretool_hook_blocks_and_says_so(agent, sent, monkeypatch, capsys):
    monkeypatch.setattr(asqav, "init", lambda **_kw: None)
    monkeypatch.setattr(asqav.Agent, "get", lambda _id: agent)
    _event(monkeypatch, tool_input={"command": LONE})
    with pytest.raises(typer.Exit) as stop:
        cli_hook.hook_pretool(clear_context=False, dry_run=False)
    assert stop.value.exit_code == 2
    assert f"blocking tool call: {said('context')}" in capsys.readouterr().err
    assert sent == []
