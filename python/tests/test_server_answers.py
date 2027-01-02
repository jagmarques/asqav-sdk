# Copyright 2026 Asqav
# SPDX-License-Identifier: Apache-2.0
"""A malformed server answer ends in a typed error, never a pass."""

from __future__ import annotations

import asyncio
import json
import socket
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Callable

import httpx
import pytest
from typer.testing import CliRunner

import asqav
from asqav import async_client, cli, strict_json
from asqav.client import _models, _transport, _verify, _vocabulary
from tests import fuzz_targets
from tests._security_helpers import Resp, isolate_transport, make_async_agent, patch_opener
from tests.test_client_hash_mode import _make_agent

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
    "verification_url": "https://stub.invalid/verify/sig_1",
    "verification_detail": DETAIL,
    "execution_evidence": {"present": False, "label": "none"},
}


@pytest.fixture(autouse=True)
def _no_network() -> Any:
    with fuzz_targets.no_network():
        yield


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
    client = httpx.Client(transport=transport, base_url="https://stub.invalid")
    real_async = httpx.AsyncClient
    monkeypatch.setattr(_transport, "_api_key", "stub")
    monkeypatch.setattr(_transport, "_api_base", "https://stub.invalid")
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
    return replace(_make_agent(), agent_id="agt_1")


def _async_agent() -> Any:
    return make_async_agent("agt_1")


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
    if name == "list_agents" and body == '{"x": 1}':
        pytest.skip("an absent list is an empty one here")
    server.answer(body)
    assert isinstance(outcome(CALLS[name]), asqav.AsqavResponseError)


@pytest.mark.parametrize("name", ["list_agents", "sign_batch"])
def test_member_that_is_no_list_is_a_response_error(server: Server, name: str) -> None:
    server.answer({"agents": None, "signatures": None})
    assert isinstance(outcome(CALLS[name]), asqav.AsqavResponseError)


def test_an_absent_agent_list_is_an_empty_one(server: Server) -> None:
    server.answer({})
    assert outcome(CALLS["list_agents"]) == []


@pytest.mark.parametrize("name", CALLS)
def test_negctl_redirect_with_a_valid_body_is_refused(server: Server, name: str) -> None:
    server.answer(VERIFIED, 302)
    error = outcome(CALLS[name])
    assert isinstance(error, asqav.APIError)
    assert error.status_code == 302


@pytest.mark.parametrize("name", ["get_agent", "async get_agent"])
def test_negctl_a_client_the_sdk_builds_follows_no_redirect(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    sent: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        sent.append(str(request.url))
        if request.url.host == "other.test":
            return httpx.Response(200, json={})
        return httpx.Response(302, headers={"Location": "https://other.test/steal"})

    transport = httpx.MockTransport(answer)
    isolate_transport(monkeypatch)
    monkeypatch.setattr(_transport, "_HTTPX_AVAILABLE", True)
    for kind in ("Client", "AsyncClient"):
        real = getattr(httpx, kind)
        monkeypatch.setattr(
            httpx, kind, lambda real=real, **options: real(transport=transport, **options)
        )
    _transport.init(api_key="stub", base_url="https://stub.invalid")
    error = outcome(CALLS[name])
    assert sent == ["https://stub.invalid/agents/agt_1"]
    assert isinstance(error, asqav.APIError)


@pytest.mark.parametrize("status", [200, 400, 502])
@pytest.mark.parametrize("name", ["verify_signature", "async verify", "get_agent"])
def test_deeply_nested_answer_is_a_client_error(server: Server, name: str, status: int) -> None:
    server.answer(DEEP, status)
    expected = asqav.AsqavResponseError if status == 200 else asqav.APIError
    assert isinstance(outcome(CALLS[name]), expected)


@pytest.mark.parametrize("value", [2**53, -(2**53)])
@pytest.mark.parametrize("loads", [strict_json.loads, strict_json.loads_profile])
def test_strict_ingest_names_deep_nesting_and_huge_integers(
    loads: Callable[[str], Any], value: int
) -> None:
    assert strict_json.loads(str(value)) == value
    beyond = value + (1 if value > 0 else -1)
    assert isinstance(
        outcome(lambda: strict_json.loads(str(beyond))), strict_json.UnsafeIntegerError
    )
    assert isinstance(outcome(lambda: loads(DEEP)), json.JSONDecodeError)
    refusal = outcome(lambda: loads(HUGE))
    assert isinstance(refusal, strict_json.UnsafeIntegerError)
    assert len(str(refusal)) < 300


@pytest.mark.parametrize("loc", [[], None, 5, {}, "body"])
def test_validation_entry_without_a_field_name(server: Server, loc: Any) -> None:
    server.answer({"detail": [{"loc": ["body", "name"], "msg": "is wrong"}]}, 422)
    assert str(outcome(CALLS["get_agent"])) == "name: is wrong"
    server.answer({"detail": [{"loc": loc, "msg": "is wrong"}]}, 422)
    error = outcome(CALLS["get_agent"])
    assert isinstance(error, asqav.APIError)
    assert error.status_code == 422
    assert str(error) == "?: is wrong"


@pytest.mark.parametrize("part", ["verification_detail", "execution_evidence"])
def test_incomplete_verification_part_is_a_response_error(server: Server, part: str) -> None:
    server.answer({**VERIFIED, part: {}})
    assert isinstance(outcome(CALLS["verify_signature"]), asqav.AsqavResponseError)


@pytest.mark.parametrize("verdict", ["false", "no", 1, [False], None])
@pytest.mark.parametrize("name", ["verify_signature", "async verify"])
def test_negctl_verdict_that_is_no_boolean_is_refused(server: Server, name: str, verdict: Any) -> None:
    # NEGCTL: the planted bad input must be refused by the code other tests use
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
    monkeypatch.setattr(_transport, "_HTTPX_AVAILABLE", False)
    for body in (b"\xff", b"<html>", DEEP.encode()):
        patch_opener(monkeypatch, lambda request: Resp(body, request.full_url))
        assert isinstance(outcome(CALLS["verify_signature"]), asqav.AsqavResponseError)
        assert isinstance(outcome(CALLS["get_agent"]), asqav.AsqavResponseError)
    good = json.dumps(VERIFIED).encode()
    patch_opener(monkeypatch, lambda request: Resp(good, request.full_url))
    assert _verify.verify("sig_1")["verified"] is True


@pytest.mark.parametrize("anchor", ["x", 1, True, [], [{}], ""])
def test_a_bitcoin_anchor_that_is_no_object_is_refused(anchor):
    assert _models._parse_bitcoin_anchor(None) is None
    assert _models._parse_bitcoin_anchor({}) is None
    outcome = None
    try:
        outcome = _models._parse_bitcoin_anchor(anchor)
    except Exception as exc:
        outcome = type(exc).__name__
    assert outcome == "AsqavResponseError"


@pytest.mark.parametrize("decision", [None, "", 1, True, [], ["permit"], {"x": 1}, "unknown"])
def test_a_policy_decision_outside_the_vocabulary_is_deny(decision):
    try:
        outcome = _vocabulary._map_policy_decision_to_decision(decision)
    except Exception as exc:
        outcome = type(exc).__name__
    assert outcome == "deny"
    assert _vocabulary._map_policy_decision_to_decision("Permit") == "allow"


def test_negctl_the_network_is_blocked() -> None:
    # NEGCTL: a planted lookup and a planted connect must both be refused
    with socket.socket() as sock:
        lookup = outcome(lambda: socket.getaddrinfo("stub.invalid", 80))
        connect = outcome(lambda: sock.connect(("127.0.0.1", 9)))
    assert (type(lookup), type(connect)) == (AssertionError, AssertionError)
    assert "network" in str(lookup)
    assert "network" in str(connect)


GROUP = {
    "id": "x_1",
    "agent_id": "agt_1",
    "config_id": "c_1",
    "min_approvals": 1,
    "total_shares": 1,
    "entity_class": "human",
    "label": "a",
    "delegator_entity_id": "e_1",
    "delegate_entity_id": "e_2",
    "expires_at": "2027-01-01T00:00:00Z",
    "created_at": 1.0,
    "is_active": True,
}
APPROVAL = {
    "session_id": "ses_1",
    "entity_id": "ent_1",
    "signatures_collected": 1,
    "approvals_required": 1,
    "status": "approved",
    "approved": True,
}
GROUP_SIGNATURE = {"signature_hex": "00", "message_hex": "00", "keypair_id": "k", "verified": True}
CERTIFICATE = {
    "agent_id": "agt_1",
    "agent_name": "a",
    "algorithm": "ml-dsa-65",
    "public_key_pem": "p",
    "key_id": "k",
    "created_at": 1.0,
    "is_revoked": False,
}
SIGNED = {
    "signature": "c2ln",
    "signature_id": "sig_1",
    "action_id": "act_1",
    "timestamp": 1.0,
    "verification_url": "https://stub.invalid/verify/sig_1",
}
YES_NO_CALLS: dict[str, tuple[Callable[[], Any], Any, Callable[[Any], Any]]] = {
    "approval": (CALLS["approve_action"], APPROVAL, lambda b: b),
    "group signature": (lambda: asqav.group_sign("k", "00"), GROUP_SIGNATURE, lambda b: b),
    "group": (CALLS["get_signing_group"], GROUP, lambda b: b),
    "new entity": (lambda: asqav.add_entity("c_1", "human", "a"), GROUP, lambda b: b),
    "entities": (lambda: asqav.list_entities("c_1")[0], GROUP, lambda b: [b]),
    "delegation": (CALLS["get_delegation"], GROUP, lambda b: b),
    "certificate": (CALLS["get_certificate"], CERTIFICATE, lambda b: b),
    "detail": (
        lambda: asqav.verify_signature("sig_1").verification_detail,
        DETAIL,
        lambda b: {**VERIFIED, "verification_detail": b},
    ),
    "evidence": (
        lambda: asqav.verify_signature("sig_1").execution_evidence,
        VERIFIED["execution_evidence"],
        lambda b: {**VERIFIED, "execution_evidence": b},
    ),
    "sign": (CALLS["sign"], SIGNED, lambda b: b),
    "async sign": (lambda: asyncio.run(_async_agent().sign("t", {})), SIGNED, lambda b: b),
    "async countersign": (
        lambda: asyncio.run(_async_agent().countersign("sig_1")),
        SIGNED,
        lambda b: b,
    ),
}
REQUIRED = [
    ("approval", "approved"),
    ("group signature", "verified"),
    ("group", "is_active"),
    ("new entity", "is_active"),
    ("entities", "is_active"),
    ("delegation", "is_active"),
    ("certificate", "is_revoked"),
    ("detail", "signer_key_match"),
    ("detail", "signature_valid"),
    ("detail", "algorithm_match"),
    ("detail", "agent_active"),
    ("evidence", "present"),
]
NULLABLE = [
    ("detail", "chain_valid", None),
    ("detail", "anchor_valid_ots", None),
    ("detail", "anchor_valid_rfc3161", None),
    ("detail", "policy_digest_resolved", None),
    ("detail", "duplicate_emission_candidate", None),
    ("evidence", "result_bound", False),
    ("evidence", "none_by_design", False),
    ("sign", "user_intent_verified", None),
    ("sign", "compliance_mode", False),
    ("async sign", "user_intent_verified", None),
    ("async countersign", "user_intent_verified", None),
]
NO_BOOLEAN = ["false", "true", "", 1, 0, [0], {}]


def _not_refused(server: Server, name: str, field: str, values: list[Any]) -> list[Any]:
    call, body, wrap = YES_NO_CALLS[name]
    passed = []
    for value in values:
        server.answer(wrap({**body, field: value}))
        if not isinstance(outcome(call), asqav.AsqavResponseError):
            passed.append(value)
    return passed


def _read(server: Server, name: str, field: str, body: dict[str, Any]) -> Any:
    call, _, wrap = YES_NO_CALLS[name]
    server.answer(wrap(body))
    return getattr(outcome(call), field, "no answer")


@pytest.mark.parametrize("name, field", REQUIRED)
def test_yes_or_no_is_only_an_exact_boolean(server: Server, name: str, field: str) -> None:
    body = YES_NO_CALLS[name][1]
    assert _not_refused(server, name, field, [*NO_BOOLEAN, None]) == []
    assert _read(server, name, field, {**body, field: True}) is True
    assert _read(server, name, field, {**body, field: False}) is False
    server.answer(YES_NO_CALLS[name][2]({k: v for k, v in body.items() if k != field}))
    assert isinstance(outcome(YES_NO_CALLS[name][0]), asqav.AsqavResponseError)


@pytest.mark.parametrize("name, field, absent", NULLABLE)
def test_a_nullable_yes_or_no_is_an_exact_boolean_or_absent(
    server: Server, name: str, field: str, absent: Any
) -> None:
    body = YES_NO_CALLS[name][1]
    assert _not_refused(server, name, field, NO_BOOLEAN) == []
    assert _read(server, name, field, {**body, field: True}) is True
    assert _read(server, name, field, {**body, field: False}) is False
    assert _read(server, name, field, {**body, field: None}) is absent
    assert _read(server, name, field, body) is absent


@pytest.mark.parametrize("label", ["anchor_pending", "valid_commitment_not_rederivable"])
def test_a_signature_is_valid_only_on_an_exact_true(label: str) -> None:
    def valid(value: Any) -> bool:
        fields = {**DETAIL, "signature_valid": value, "validation_label": label}
        detail = _models.VerificationDetail(**fields)
        return _verify._signature_valid(
            SimpleNamespace(verified=False, verification_detail=detail)
        )

    assert [v for v in [*NO_BOOLEAN, None, False] if valid(v)] == []
    assert valid(True) is True


POLICY = {"name": "p", "is_active": True, "action_pattern": "other:*", "action": "block"}
#: A change to the policy above, and whether the action is then cleared
COMPLETE = [
    ({}, True),
    ({"action_pattern": "*"}, False),
    ({"action_pattern": "*", "action": "block_and_alert"}, False),
    ({"action_pattern": "*", "action": "alert"}, True),
    ({"action_pattern": "*", "action": "suspend_agent"}, True),
    ({"action_pattern": "*", "is_active": False}, True),
]


def _preflight(server: Server, make: Callable[[], Any], row: Any) -> Any:
    server.answer({"revoked": False, "suspended": False}, path="/agents/agt_1/status")
    server.answer([row], path="/policies")
    result = make().preflight("t")
    return asyncio.run(result) if asyncio.iscoroutine(result) else result


@pytest.mark.parametrize("make", [_agent, _async_agent])
@pytest.mark.parametrize(
    "row",
    [
        {},
        None,
        "x",
        [],
        *({k: v for k, v in POLICY.items() if k != gone} for gone in POLICY if gone != "name"),
        *({**POLICY, "is_active": v} for v in [*NO_BOOLEAN, None]),
        *({**POLICY, "action_pattern": v} for v in ["", " ", None, 1, ["*"]]),
        *({**POLICY, "action": v} for v in ["", "BLOCK", "log", None, 1, ["block"]]),
    ],
    ids=repr,
)
def test_preflight_does_not_clear_on_a_malformed_policy(
    server: Server, make: Callable[[], Any], row: Any
) -> None:
    for change, cleared in COMPLETE:
        result = _preflight(server, make, {**POLICY, **change})
        assert (result.cleared, result.policy_allowed) == (cleared, cleared), change
        assert result.checks_complete is True, change
    result = _preflight(server, make, row)
    assert (result.cleared, result.checks_complete) == (False, False)


def test_command_line_reads_no_yes_from_truthiness(
    server: Server, monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    monkeypatch.setattr(cli, "_init_sdk", lambda: None)
    bundle = tmp_path / "bundle.json"
    bundle.write_text("{}")
    server.answer({"bundle_signature_valid": "false", "per_receipt": [{"record_id": "r_9"}]})
    checked = CliRunner().invoke(cli.app, ["audit-pack", "verify", str(bundle)])
    assert checked.exit_code == 1
    assert "INVALID" in checked.output
    assert "r_9" in checked.output
    server.answer([{**POLICY, "is_active": "false"}])
    assert "[inactive]" in CliRunner().invoke(cli.app, ["policies", "list"]).output
    states = ((None, "unknown"), ("false", "unknown"), (True, "revoked"), (False, "active"))
    for value, state in states:
        rows = [{"id": "k_1", "revoked": value}]
        monkeypatch.setattr(cli, "_session_request", lambda *_, rows=rows: rows)
        assert f"[{state}]" in CliRunner().invoke(cli.app, ["keys", "list"]).output


@pytest.mark.parametrize("command", [["agents", "list"], ["whoami"]], ids=" ".join)
def test_negctl_an_agent_command_reads_no_agents_only_from_a_list(server, monkeypatch, command):
    monkeypatch.setattr(asqav, "init", lambda **_: None)
    monkeypatch.setattr(cli, "_init_sdk", lambda: None)
    monkeypatch.setenv("ASQAV_API_KEY", "sk_stub")
    # NEGCTL: an object in place of the list may not read as no agents
    for body in ({}, {"agents": None}, {"detail": "x"}, None):
        server.answer(body)
        result = CliRunner().invoke(cli.app, command)
        assert result.exit_code == 1, body
        assert "response is not a JSON array" in result.output
    server.answer({"agents": []})
    assert CliRunner().invoke(cli.app, command).exit_code == 0


LIST_COMMANDS = {
    "policies list": None,
    "webhooks list": None,
    "webhooks events": None,
    "keys list": None,
    "compliance templates": None,
    "compliance reports": "reports",
    "observability metrics": "metrics",
}


@pytest.mark.parametrize("command", LIST_COMMANDS)
def test_negctl_a_list_command_reads_empty_only_from_a_list(server, monkeypatch, command):
    member = LIST_COMMANDS[command]
    monkeypatch.setattr(cli, "_init_sdk", lambda: None)
    monkeypatch.setattr(
        cli, "_session_request", lambda *_: _transport._get("/keys")
    )
    # NEGCTL: an object or a scalar in place of the list may not read as empty
    for body in ({}, {"detail": "x"}, {"reports": None, "metrics": None}, None, 7):
        server.answer(body)
        result = CliRunner().invoke(cli.app, command.split())
        assert result.exit_code == 1, (body, result.output)
        assert "response is not a JSON array" in result.output
    server.answer({member: []} if member else [])
    assert CliRunner().invoke(cli.app, command.split()).exit_code == 0
