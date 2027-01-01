"""Every id in a request path stays one segment, in both clients."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import fields
from typing import Any

import pytest

from asqav import async_client, client
from asqav.client import Agent, _transport, _verify
from tests._security_helpers import BAD_ID, ENCODED_ID, caught, make_agent

BASE = "https://api.example.test/api/v1"


class _Stop(Exception):
    """Ends a call once its path is known."""


def _in_session(agent: Any) -> Any:
    agent._session_id = BAD_ID
    return agent


SYNC_CASES: dict[str, tuple[Callable[[], Any], str]] = {
    "get agent": (lambda: Agent.get(BAD_ID), "/agents/{}"),
    "delegate": (lambda: make_agent(BAD_ID).delegate("child"), "/agents/{}/delegate"),
    "sign": (lambda: make_agent(BAD_ID).sign("t", {}), "/agents/{}/sign"),
    "sign_batch": (
        lambda: make_agent(BAD_ID).sign_batch([{"action_type": "t"}]), "/agents/{}/sign-batch",
    ),
    "countersign agent": (
        lambda: make_agent(BAD_ID).countersign("sig_1"), "/agents/{}/countersign/sig_1",
    ),
    "countersign signature": (
        lambda: make_agent().countersign(BAD_ID), "/agents/agt_123/countersign/{}",
    ),
    "issue_token": (lambda: make_agent(BAD_ID).issue_token(), "/agents/{}/tokens"),
    "issue_sd_token": (lambda: make_agent(BAD_ID).issue_sd_token({}), "/agents/{}/tokens/sd"),
    "end_session": (lambda: _in_session(make_agent()).end_session(), "/sessions/{}"),
    "revoke": (lambda: make_agent(BAD_ID).revoke(), "/agents/{}/revoke"),
    "suspend": (lambda: make_agent(BAD_ID).suspend(), "/agents/{}/suspend"),
    "unsuspend": (lambda: make_agent(BAD_ID).unsuspend(), "/agents/{}/unsuspend"),
    "decommission": (lambda: make_agent(BAD_ID).decommission(), "/agents/{}/decommission"),
    "quarantine": (lambda: make_agent(BAD_ID).quarantine(), "/agents/{}/quarantine"),
    "unquarantine": (lambda: make_agent(BAD_ID).unquarantine(), "/agents/{}/unquarantine"),
    "is_revoked": (lambda: make_agent(BAD_ID).is_revoked, "/agents/{}/status"),
    "is_suspended": (lambda: make_agent(BAD_ID).is_suspended, "/agents/{}/status"),
    "certificate": (lambda: make_agent(BAD_ID).get_certificate(), "/agents/{}/certificate"),
    "session signatures": (
        lambda: client.get_session_signatures(BAD_ID), "/sessions/{}/signatures",
    ),
    "emergency_halt": (lambda: client.emergency_halt(BAD_ID), "/orgs/{}/emergency-halt"),
    "applied attestation": (
        lambda: client.post_applied_attestation(
            BAD_ID, applied_at="2026-01-01T00:00:00Z", outcome="success",
            executor_pubkey_b64="cGs=", executor_algorithm="ed25519", signature_b64="c2ln",
        ),
        "/signatures/{}/applied-attestation",
    ),
    "approve_action": (
        lambda: client.approve_action(BAD_ID, "ent_1"), "/signing-groups/sessions/{}/approve",
    ),
    "action status": (lambda: client.get_action_status(BAD_ID), "/signing-groups/sessions/{}"),
    "get delegation": (lambda: client.get_delegation(BAD_ID), "/signing-groups/delegations/{}"),
    "revoke delegation": (
        lambda: client.revoke_delegation(BAD_ID), "/signing-groups/delegations/{}",
    ),
    "get risk rule": (lambda: client.get_risk_rule(BAD_ID), "/risk-rules/{}"),
    "update risk rule": (lambda: client.update_risk_rule(BAD_ID, priority=1), "/risk-rules/{}"),
    "delete risk rule": (lambda: client.delete_risk_rule(BAD_ID), "/risk-rules/{}"),
    "get group": (lambda: client.get_signing_group(BAD_ID), "/signing-groups/configs/{}"),
    "update group": (
        lambda: client.update_signing_group(BAD_ID, min_approvals=2), "/signing-groups/configs/{}",
    ),
    "add entity": (
        lambda: client.add_entity(BAD_ID, entity_class="B", label="l"),
        "/signing-groups/configs/{}/entities",
    ),
    "list entities": (
        lambda: client.list_entities(BAD_ID), "/signing-groups/configs/{}/entities",
    ),
    "remove entity": (lambda: client.remove_entity(BAD_ID), "/signing-groups/entities/{}"),
    "get keypair": (lambda: client.get_keypair(BAD_ID), "/signing-groups/keypairs/{}"),
    "group sign": (
        lambda: client.group_sign(BAD_ID, "deadbeef"), "/signing-groups/keypairs/{}/sign",
    ),
    "refresh keypair": (
        lambda: client.refresh_keypair(BAD_ID), "/signing-groups/keypairs/{}/refresh",
    ),
    "recover share": (
        lambda: client.recover_share(BAD_ID, "ent_1", ["ent_2"]),
        "/signing-groups/keypairs/{}/recover",
    ),
}


@pytest.mark.parametrize("name", SYNC_CASES)
def test_client_sends_each_id_as_one_path_segment(monkeypatch, name: str) -> None:
    invoke, route = SYNC_CASES[name]
    paths: list[str] = []

    def record(_method: str, path: str, *_args: Any) -> dict[str, Any]:
        paths.append(path)
        raise _Stop

    monkeypatch.setattr(_transport, "_request", record)
    caught(invoke)
    assert paths == [route.format(ENCODED_ID)]


def test_preflight_sends_the_agent_id_as_one_path_segment(monkeypatch) -> None:
    paths: list[str] = []
    monkeypatch.setattr(_transport, "_get", lambda path: paths.append(path) or {})
    make_agent(BAD_ID).preflight("t")
    assert paths[0] == f"/agents/{ENCODED_ID}/status"


def _async_agent(agent_id: str = "agt_123") -> async_client.AsyncAgent:
    agent = make_agent(agent_id)
    return async_client.AsyncAgent(
        **{f.name: getattr(agent, f.name) for f in fields(agent) if f.init}
    )


ASYNC_CASES: dict[str, tuple[Callable[[], Any], str]] = {
    "get agent": (lambda: async_client.AsyncAgent.get(BAD_ID), "/agents/{}"),
    "sign": (lambda: _async_agent(BAD_ID).sign("t", {}), "/agents/{}/sign"),
    "countersign agent": (
        lambda: _async_agent(BAD_ID).countersign("sig_1"), "/agents/{}/countersign/sig_1",
    ),
    "countersign signature": (
        lambda: _async_agent().countersign(BAD_ID), "/agents/agt_123/countersign/{}",
    ),
    "end_session": (lambda: _in_session(_async_agent()).end_session(), "/sessions/{}"),
    "preflight": (lambda: _async_agent(BAD_ID).preflight("t"), "/agents/{}/status"),
    "verify": (lambda: _async_agent().verify(BAD_ID), BASE + "/verify/{}"),
}


@pytest.mark.parametrize("name", ASYNC_CASES)
def test_async_client_sends_each_id_as_one_path_segment(monkeypatch, name: str) -> None:
    invoke, route = ASYNC_CASES[name]
    paths: list[str] = []

    async def record(_client: Any, _verb: str, _base: str, path: str, **_kwargs: Any) -> Any:
        paths.append(path)
        raise _Stop

    monkeypatch.setattr(_transport, "_api_key", "sk_test")
    monkeypatch.setattr(_transport, "_api_base", BASE)
    monkeypatch.setattr(async_client, "_send", record)
    caught(lambda: asyncio.run(invoke()))
    assert paths[0] == route.format(ENCODED_ID)


def test_verify_signature_sends_the_id_as_one_path_segment(monkeypatch) -> None:
    urls: list[str] = []

    def record(url: str) -> dict[str, Any]:
        urls.append(url)
        raise _Stop

    monkeypatch.setattr(_transport, "_api_base", BASE)
    monkeypatch.setattr(_verify, "_fetch_verification", record)
    caught(lambda: client.verify_signature(BAD_ID))
    assert urls == [f"{BASE}/verify/{ENCODED_ID}"]


@pytest.mark.parametrize("bad", ["", ".", ".."])
def test_an_id_that_names_another_route_is_refused(monkeypatch, bad: str) -> None:
    paths: list[str] = []
    monkeypatch.setattr(_transport, "_get", lambda path: paths.append(path) or {})
    error = caught(lambda: Agent.get(bad))
    assert isinstance(error, ValueError) and "refusing path identifier" in str(error)
    assert paths == []
