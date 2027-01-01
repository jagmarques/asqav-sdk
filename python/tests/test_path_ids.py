"""Every id in a request path stays one segment, in both clients."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any

import httpx
import pytest

from asqav import async_client, client
from asqav.client import Agent, _transport, _verify
from tests._security_helpers import (
    BAD_ID,
    ENCODED_ID,
    HTTPS_BASE,
    caught,
    make_agent,
    make_async_agent,
)
from tests.test_server_answers import SIGNED, VERIFIED


class _Stop(Exception):
    """Ends a call once its path is known."""


def _in_session(agent: Any) -> Any:
    agent._session_id = BAD_ID
    return agent


SYNC_CASES: dict[str, tuple[Callable[[], Any], str]] = {
    "get agent": (lambda: Agent.get(BAD_ID), "GET /agents/{}"),
    "delegate": (lambda: make_agent(BAD_ID).delegate("child"), "POST /agents/{}/delegate"),
    "sign": (lambda: make_agent(BAD_ID).sign("t", {}), "POST /agents/{}/sign"),
    "sign_batch": (
        lambda: make_agent(BAD_ID).sign_batch([{"action_type": "t"}]), "POST /agents/{}/sign-batch",
    ),
    "countersign agent": (
        lambda: make_agent(BAD_ID).countersign("sig_1"), "POST /agents/{}/countersign/sig_1",
    ),
    "countersign signature": (
        lambda: make_agent().countersign(BAD_ID), "POST /agents/agt_123/countersign/{}",
    ),
    "issue_token": (lambda: make_agent(BAD_ID).issue_token(), "POST /agents/{}/tokens"),
    "issue_sd_token": (lambda: make_agent(BAD_ID).issue_sd_token({}), "POST /agents/{}/tokens/sd"),
    "end_session": (lambda: _in_session(make_agent()).end_session(), "PATCH /sessions/{}"),
    "revoke": (lambda: make_agent(BAD_ID).revoke(), "POST /agents/{}/revoke"),
    "suspend": (lambda: make_agent(BAD_ID).suspend(), "POST /agents/{}/suspend"),
    "unsuspend": (lambda: make_agent(BAD_ID).unsuspend(), "POST /agents/{}/unsuspend"),
    "decommission": (lambda: make_agent(BAD_ID).decommission(), "POST /agents/{}/decommission"),
    "quarantine": (lambda: make_agent(BAD_ID).quarantine(), "POST /agents/{}/quarantine"),
    "unquarantine": (lambda: make_agent(BAD_ID).unquarantine(), "POST /agents/{}/unquarantine"),
    "is_revoked": (lambda: make_agent(BAD_ID).is_revoked, "GET /agents/{}/status"),
    "is_suspended": (lambda: make_agent(BAD_ID).is_suspended, "GET /agents/{}/status"),
    "certificate": (lambda: make_agent(BAD_ID).get_certificate(), "GET /agents/{}/certificate"),
    "session signatures": (
        lambda: client.get_session_signatures(BAD_ID), "GET /sessions/{}/signatures",
    ),
    "emergency_halt": (lambda: client.emergency_halt(BAD_ID), "POST /orgs/{}/emergency-halt"),
    "applied attestation": (
        lambda: client.post_applied_attestation(
            BAD_ID, applied_at="2026-01-01T00:00:00Z", outcome="success",
            executor_pubkey_b64="cGs=", executor_algorithm="ed25519", signature_b64="c2ln",
        ),
        "POST /signatures/{}/applied-attestation",
    ),
    "approve_action": (
        lambda: client.approve_action(BAD_ID, "ent_1"), "POST /signing-groups/sessions/{}/approve",
    ),
    "action status": (lambda: client.get_action_status(BAD_ID), "GET /signing-groups/sessions/{}"),
    "get delegation": (lambda: client.get_delegation(BAD_ID), "GET /signing-groups/delegations/{}"),
    "revoke delegation": (
        lambda: client.revoke_delegation(BAD_ID), "DELETE /signing-groups/delegations/{}",
    ),
    "get risk rule": (lambda: client.get_risk_rule(BAD_ID), "GET /risk-rules/{}"),
    "update risk rule": (lambda: client.update_risk_rule(BAD_ID, priority=1), "PUT /risk-rules/{}"),
    "delete risk rule": (lambda: client.delete_risk_rule(BAD_ID), "DELETE /risk-rules/{}"),
    "get group": (lambda: client.get_signing_group(BAD_ID), "GET /signing-groups/configs/{}"),
    "update group": (
        lambda: client.update_signing_group(BAD_ID, min_approvals=2),
        "PUT /signing-groups/configs/{}",
    ),
    "add entity": (
        lambda: client.add_entity(BAD_ID, entity_class="B", label="l"),
        "POST /signing-groups/configs/{}/entities",
    ),
    "list entities": (
        lambda: client.list_entities(BAD_ID), "GET /signing-groups/configs/{}/entities",
    ),
    "remove entity": (lambda: client.remove_entity(BAD_ID), "DELETE /signing-groups/entities/{}"),
    "get keypair": (lambda: client.get_keypair(BAD_ID), "GET /signing-groups/keypairs/{}"),
    "group sign": (
        lambda: client.group_sign(BAD_ID, "deadbeef"), "POST /signing-groups/keypairs/{}/sign",
    ),
    "refresh keypair": (
        lambda: client.refresh_keypair(BAD_ID), "POST /signing-groups/keypairs/{}/refresh",
    ),
    "recover share": (
        lambda: client.recover_share(BAD_ID, "ent_1", ["ent_2"]),
        "POST /signing-groups/keypairs/{}/recover",
    ),
}


@pytest.mark.parametrize("name", SYNC_CASES)
def test_client_sends_each_id_as_one_path_segment(monkeypatch, name: str) -> None:
    invoke, route = SYNC_CASES[name]
    requests: list[str] = []

    def record(method: str, path: str, *_args: Any) -> dict[str, Any]:
        requests.append(f"{method} {path}")
        raise _Stop

    monkeypatch.setattr(_transport, "_request", record)
    caught(invoke)
    assert requests == [route.format(ENCODED_ID)]


def test_preflight_sends_the_agent_id_as_one_path_segment(monkeypatch) -> None:
    paths: list[str] = []
    monkeypatch.setattr(_transport, "_get", lambda path: paths.append(path) or {})
    make_agent(BAD_ID).preflight("t")
    assert paths[0] == f"/agents/{ENCODED_ID}/status"


ASYNC_CASES: dict[str, tuple[Callable[[], Any], str]] = {
    "get agent": (lambda: async_client.AsyncAgent.get(BAD_ID), "GET /agents/{}"),
    "sign": (lambda: make_async_agent(BAD_ID).sign("t", {}), "POST /agents/{}/sign"),
    "countersign agent": (
        lambda: make_async_agent(BAD_ID).countersign("sig_1"), "POST /agents/{}/countersign/sig_1",
    ),
    "countersign signature": (
        lambda: make_async_agent().countersign(BAD_ID), "POST /agents/agt_123/countersign/{}",
    ),
    "end_session": (lambda: _in_session(make_async_agent()).end_session(), "PATCH /sessions/{}"),
    "verify": (lambda: make_async_agent().verify(BAD_ID), f"GET {HTTPS_BASE}/verify/{{}}"),
}


#: Every field the async calls read, so each of them has to succeed
ANSWER = {
    **VERIFIED, **SIGNED, "signature_id": BAD_ID,
    "name": "n", "public_key": "pk", "key_id": "kid", "capabilities": [], "created_at": 1.0,
    "status": "completed", "started_at": 1.0, "revoked": False, "suspended": False,
}


def _async_requests(monkeypatch, invoke: Callable[[], Any]) -> list[str]:
    """Method and path of each request of one successful async call."""
    requests: list[str] = []

    async def record(_client: Any, verb: str, _base: str, path: str, **_kwargs: Any) -> Any:
        requests.append(f"{verb.upper()} {path}")
        return httpx.Response(200, json=[] if path == "/policies" else ANSWER)

    monkeypatch.setattr(_transport, "_api_key", "sk_test")
    monkeypatch.setattr(_transport, "_api_base", HTTPS_BASE)
    monkeypatch.setattr(async_client, "_send", record)
    asyncio.run(invoke())
    return requests


@pytest.mark.parametrize("name", ASYNC_CASES)
def test_async_client_sends_each_id_as_one_path_segment(monkeypatch, name: str) -> None:
    invoke, route = ASYNC_CASES[name]
    assert _async_requests(monkeypatch, invoke) == [route.format(ENCODED_ID)]


def test_async_preflight_sends_the_agent_id_as_one_path_segment(monkeypatch) -> None:
    requests = _async_requests(monkeypatch, lambda: make_async_agent(BAD_ID).preflight("t"))
    assert requests == [f"GET /agents/{ENCODED_ID}/status", "GET /policies"]


def test_verify_signature_sends_the_id_as_one_path_segment(monkeypatch) -> None:
    urls: list[str] = []

    def record(url: str) -> dict[str, Any]:
        urls.append(url)
        raise _Stop

    monkeypatch.setattr(_transport, "_api_base", HTTPS_BASE)
    monkeypatch.setattr(_verify, "_fetch_verification", record)
    caught(lambda: client.verify_signature(BAD_ID))
    assert urls == [f"{HTTPS_BASE}/verify/{ENCODED_ID}"]


@pytest.mark.parametrize("bad", ["", ".", ".."])
def test_an_id_that_names_another_route_is_refused(monkeypatch, bad: str) -> None:
    paths: list[str] = []
    monkeypatch.setattr(_transport, "_get", lambda path: paths.append(path) or {})
    error = caught(lambda: Agent.get(bad))
    assert isinstance(error, ValueError) and "refusing path identifier" in str(error)
    assert paths == []


VERIFY_CALLS = {
    "sync": lambda: client.verify_signature("sig_1"),
    "async": lambda: asyncio.run(make_async_agent().verify("sig_1")),
}


@pytest.mark.parametrize("name", VERIFY_CALLS)
def test_negctl_a_verified_answer_for_another_signature_is_refused(monkeypatch, name: str) -> None:
    answers = [VERIFIED, {**VERIFIED, "signature_id": "sig_2"}]

    async def async_answer(*_args: Any, **_kwargs: Any) -> Any:
        return httpx.Response(200, json=answers.pop(0))

    monkeypatch.setattr(_transport, "_api_key", "sk_test")
    monkeypatch.setattr(_transport, "_api_base", HTTPS_BASE)
    monkeypatch.setattr(async_client, "_send", async_answer)
    monkeypatch.setattr(_verify, "_fetch_verification", lambda _url: answers.pop(0))
    assert VERIFY_CALLS[name]().signature_id == "sig_1"
    error = caught(VERIFY_CALLS[name])
    assert isinstance(error, client.AsqavResponseError) and "'sig_2'" in str(error)
