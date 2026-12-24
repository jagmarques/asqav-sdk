# Copyright 2026 Asqav
# SPDX-License-Identifier: Apache-2.0
"""A malformed server answer ends in a typed error, never a pass."""

from __future__ import annotations

import asyncio
import json
from typing import Any, Callable

import httpx
import pytest

import asqav
from asqav import async_client, strict_json
from asqav.client import _models, _transport, _verify, _vocabulary

DEEP = "[" * 100_000 + "]" * 100_000
HUGE = '{"n": ' + "9" * 5000 + "}"
DETAIL = {
    "signer_key_match": True,
    "signature_valid": True,
    "algorithm_match": True,
    "agent_active": True,
    "validation_label": "valid",
}
VERIFIED = {
    "signature_id": "sig_1",
    "agent_id": "agt_1",
    "agent_name": "a",
    "action_id": "act_1",
    "action_type": "t",
    "signature": "c2ln",
    "algorithm": "ml-dsa-65",
    "signed_at": 1.0,
    "verified": True,
    "verification_url": "https://example.test/verify/sig_1",
    "verification_detail": DETAIL,
    "execution_evidence": {"present": False, "label": "none"},
}


class Server:
    def __init__(self) -> None:
        self.routes: dict[str, tuple[int, str]] = {}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        status, text = self.routes.get(request.url.path, self.routes.get("*", (404, "{}")))
        return httpx.Response(status, text=text)

    def answer(self, body: Any, status: int = 200, path: str = "*") -> None:
        self.routes[path] = (status, body if isinstance(body, str) else json.dumps(body))


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Server:
    server = Server()
    transport = httpx.MockTransport(server)
    client = httpx.Client(transport=transport, base_url="https://example.test")
    real_async = httpx.AsyncClient
    monkeypatch.setattr(_transport, "_api_key", "stub")
    monkeypatch.setattr(_transport, "_api_base", "https://example.test")
    monkeypatch.setattr(_transport, "_client", client)
    monkeypatch.setattr(httpx, "get", lambda url, **_: client.get(url))
    monkeypatch.setattr(
        async_client.httpx,
        "AsyncClient",
        lambda **options: real_async(transport=transport, **options),
    )
    return server


def outcome(call: Callable[[], Any]) -> Any:
    try:
        return call()
    except Exception as exc:
        return exc


def _agent() -> Any:
    return asqav.Agent(
        agent_id="agt_1",
        name="a",
        public_key="",
        key_id="",
        algorithm="ml-dsa-65",
        capabilities=[],
        created_at=0.0,
    )


def _async_agent() -> Any:
    return async_client.AsyncAgent(
        agent_id="agt_1",
        name="a",
        public_key="",
        key_id="",
        algorithm="ml-dsa-65",
        capabilities=[],
        created_at=0.0,
    )


CALLS: dict[str, Callable[[], Any]] = {
    "verify_signature": lambda: asqav.verify_signature("sig_1"),
    "async verify": lambda: asyncio.run(_async_agent().verify("sig_1")),
    "list_agents": lambda: asqav.list_agents(),
    "get_agent": lambda: asqav.Agent.get("agt_1"),
    "async get_agent": lambda: asyncio.run(async_client.AsyncAgent.get("agt_1")),
    "sign": lambda: _agent().sign("t", {}),
    "sign_batch": lambda: _agent().sign_batch([{"action_type": "t"}]),
    "start_session": lambda: _agent().start_session(),
    "async start_session": lambda: asyncio.run(_async_agent().start_session()),
    "get_certificate": lambda: _agent().get_certificate(),
    "is_revoked": lambda: _agent().is_revoked,
    "is_suspended": lambda: _agent().is_suspended,
    "issue_token": lambda: _agent().issue_token(),
    "issue_sd_token": lambda: _agent().issue_sd_token({"a": 1}),
    "delegate": lambda: _agent().delegate("child"),
    "session signatures": lambda: asqav.get_session_signatures("ses_1"),
    "get_action_status": lambda: asqav.get_action_status("ses_1"),
    "approve_action": lambda: asqav.approve_action("ses_1", "ent_1"),
    "list_sessions": lambda: asqav.list_sessions(),
    "list_risk_rules": lambda: asqav.list_risk_rules(),
    "get_risk_rule": lambda: asqav.get_risk_rule("r_1"),
    "list_delegations": lambda: asqav.list_delegations(),
    "get_delegation": lambda: asqav.get_delegation("d_1"),
    "list_entities": lambda: asqav.list_entities("c_1"),
    "get_signing_group": lambda: asqav.get_signing_group("agt_1"),
}


@pytest.mark.parametrize("body", ["null", "7", '"x"', "[null]", '{"x": 1}'])
@pytest.mark.parametrize("name", CALLS)
def test_answer_of_the_wrong_shape_is_a_response_error(
    server: Server, name: str, body: str
) -> None:
    if name in ("list_agents", "sign_batch") and body == '{"x": 1}':
        pytest.skip("an absent list is an empty one here")
    server.answer(body)
    assert isinstance(outcome(CALLS[name]), asqav.AsqavResponseError)


@pytest.mark.parametrize("name", ["list_agents", "sign_batch"])
def test_member_that_is_no_list_is_a_response_error(server: Server, name: str) -> None:
    server.answer({"agents": None, "signatures": None})
    assert isinstance(outcome(CALLS[name]), asqav.AsqavResponseError)


def test_absent_list_is_empty(server: Server) -> None:
    server.answer({})
    assert outcome(CALLS["list_agents"]) == []
    assert outcome(CALLS["sign_batch"]) == []


@pytest.mark.parametrize("status", [200, 400, 502])
@pytest.mark.parametrize("name", ["verify_signature", "async verify", "get_agent"])
def test_deeply_nested_answer_is_a_client_error(server: Server, name: str, status: int) -> None:
    server.answer(DEEP, status)
    expected = asqav.AsqavResponseError if status == 200 else asqav.APIError
    assert isinstance(outcome(CALLS[name]), expected)


@pytest.mark.parametrize("loads", [strict_json.loads, strict_json.loads_profile])
def test_strict_ingest_names_deep_nesting_and_huge_integers(loads: Callable[[str], Any]) -> None:
    assert isinstance(outcome(lambda: loads(DEEP)), json.JSONDecodeError)
    refusal = outcome(lambda: loads(HUGE))
    assert isinstance(refusal, strict_json.UnsafeIntegerError)
    assert len(str(refusal)) < 300


@pytest.mark.parametrize("value", [2**53, -(2**53)])
def test_strict_ingest_keeps_the_canonical_bounds(value: int) -> None:
    assert strict_json.loads(str(value)) == value
    beyond = value + (1 if value > 0 else -1)
    assert isinstance(
        outcome(lambda: strict_json.loads(str(beyond))), strict_json.UnsafeIntegerError
    )


@pytest.mark.parametrize("loc", [[], None, 5, {}, "body"])
def test_validation_entry_without_a_field_name(server: Server, loc: Any) -> None:
    server.answer({"detail": [{"loc": loc, "msg": "is wrong"}]}, 422)
    error = outcome(CALLS["get_agent"])
    assert isinstance(error, asqav.APIError)
    assert error.status_code == 422
    assert str(error) == "?: is wrong"


def test_validation_entry_names_its_field(server: Server) -> None:
    server.answer({"detail": [{"loc": ["body", "name"], "msg": "is wrong"}]}, 422)
    assert str(outcome(CALLS["get_agent"])) == "name: is wrong"


@pytest.mark.parametrize("part", ["verification_detail", "execution_evidence"])
def test_incomplete_verification_part_is_a_response_error(server: Server, part: str) -> None:
    server.answer({**VERIFIED, part: {}})
    assert isinstance(outcome(CALLS["verify_signature"]), asqav.AsqavResponseError)


@pytest.mark.parametrize("verdict", ["false", "no", 1, [False], None])
@pytest.mark.parametrize("name", ["verify_signature", "async verify"])
def test_verdict_that_is_no_boolean_is_refused(server: Server, name: str, verdict: Any) -> None:
    server.answer({**VERIFIED, "verified": verdict})
    assert isinstance(outcome(CALLS[name]), asqav.AsqavResponseError)


def test_output_check_does_not_pass_on_a_verdict_that_is_no_boolean(server: Server) -> None:
    digest = asqav.client._common._hash_value("out")
    server.answer({**VERIFIED, "verified": True, "payload": {"output_hash": digest}})
    assert asqav.verify_output("sig_1", "out")["verified"] is True
    server.answer({**VERIFIED, "verified": "false", "payload": {"output_hash": digest}})
    assert asqav.verify_output("sig_1", "out")["verified"] is False


@pytest.mark.parametrize("make", [_agent, _async_agent])
@pytest.mark.parametrize(
    "status", [{}, {"revoked": False}, {"suspended": False}, {"revoked": None, "suspended": None}]
)
def test_preflight_does_not_clear_on_an_unknown_status(
    server: Server, make: Callable[[], Any], status: dict[str, Any]
) -> None:
    def check(answer: dict[str, Any]) -> Any:
        server.answer(answer, path="/agents/agt_1/status")
        server.answer([], path="/policies")
        result = make().preflight("t")
        return asyncio.run(result) if asyncio.iscoroutine(result) else result

    assert check({"revoked": False, "suspended": False}).cleared is True
    refused = check(status)
    assert (refused.cleared, refused.checks_complete) == (False, False)


def test_urllib_route_maps_malformed_answers(
    monkeypatch: pytest.MonkeyPatch, server: Server
) -> None:
    import io
    import urllib.request

    monkeypatch.setattr(_transport, "_HTTPX_AVAILABLE", False)
    for body in (b"\xff", b"<html>", DEEP.encode()):
        monkeypatch.setattr(urllib.request, "urlopen", lambda *_, **__: io.BytesIO(body))
        assert isinstance(outcome(CALLS["verify_signature"]), asqav.AsqavResponseError)
        assert isinstance(outcome(CALLS["get_agent"]), asqav.AsqavResponseError)
    monkeypatch.setattr(
        urllib.request, "urlopen", lambda *_, **__: io.BytesIO(json.dumps(VERIFIED).encode())
    )
    assert _verify.verify("sig_1")["verified"] is True


@pytest.mark.parametrize("anchor", ["x", 1, True, [], [{}], ""])
def test_a_bitcoin_anchor_that_is_no_object_is_refused(anchor):
    outcome = None
    try:
        outcome = _models._parse_bitcoin_anchor(anchor)
    except Exception as exc:
        outcome = type(exc).__name__
    assert outcome == "AsqavResponseError"


@pytest.mark.parametrize("anchor", [None, {}])
def test_an_absent_bitcoin_anchor_stays_absent(anchor):
    assert _models._parse_bitcoin_anchor(anchor) is None


@pytest.mark.parametrize("decision", [None, "", 1, True, [], ["permit"], {"x": 1}, "unknown"])
def test_a_policy_decision_outside_the_vocabulary_is_deny(decision):
    try:
        outcome = _vocabulary._map_policy_decision_to_decision(decision)
    except Exception as exc:
        outcome = type(exc).__name__
    assert outcome == "deny"
    assert _vocabulary._map_policy_decision_to_decision("Permit") == "allow"
