"""sign_batch and AsyncAgent.sign run the checks and hooks of Agent.sign."""

from __future__ import annotations

import asyncio
import copy
import json
from collections.abc import Iterator
from typing import Any

import pytest

from asqav import _detectors, async_client, hooks
from asqav._detectors import DetectorBlockedError, DetectorResult
from asqav.client import AsqavResponseError, AsqavValidationError, _transport
from tests._security_helpers import caught, make_agent, make_async_agent

SCHEMA = {"user_id": {"type": "string", "required": True}}


def _answer(number: int = 1) -> dict[str, Any]:
    return {
        "signature": {"alg": "ML-DSA-65", "kid": "iss_1", "sig": "c2ln"},
        "signature_id": f"sig_{number}",
        "action_id": f"act_{number}",
        "timestamp": 1700000000.0,
        "verification_url": f"https://verify.test/sig_{number}",
        "algorithm": "ML-DSA-65",
        "compliance_mode": True,
        "receipt_type": "protectmcp:decision",
        "payload": {"decision": "allow"},
        "anchors": [{"type": "rfc3161", "value": "AAAA"}],
    }


@pytest.fixture(autouse=True)
def _empty_registries(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setattr(_transport, "_mode", "full-payload")
    hooks.clear_hooks()
    _detectors.clear_detectors()
    yield
    hooks.clear_hooks()
    _detectors.clear_detectors()


class Door:
    """One way to sign, the requests it sent and the action bodies in them."""

    def __init__(self, name: str, monkeypatch: pytest.MonkeyPatch) -> None:
        self.name = name
        self.sent: list[dict[str, Any]] = []
        self.requests: list[dict[str, Any]] = []
        self.events: list[tuple[str, str]] = []

        def record(body: dict[str, Any]) -> dict[str, Any]:
            """Keep the request as it was when sent."""
            self.requests.append(copy.deepcopy(body))
            self.events.append(("send", json.dumps(body)))
            return self.requests[-1]

        def post(path: str, body: dict[str, Any]) -> dict[str, Any]:
            self.sent += record(body)["actions"]
            return {"signatures": [_answer(n) for n, _ in enumerate(body["actions"], 1)]}

        async def async_post(path: str, body: dict[str, Any]) -> dict[str, Any]:
            self.sent.append(record(body))
            return _answer()

        monkeypatch.setattr(_transport, "_post", post)
        monkeypatch.setattr(async_client, "_async_post", async_post)

    def sign(self, context: dict[str, Any], **options: Any) -> Any:
        if self.name == "async":
            return asyncio.run(make_async_agent().sign("api:call", context, **options))
        actions = [{"action_type": "api:call", "context": context}]
        return make_agent().sign_batch(actions, **options)[0]


@pytest.fixture(params=["batch", "async"])
def door(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Door:
    return Door(request.param, monkeypatch)


class _RefuseFlagged:
    name = "refuse-flagged"

    def inspect(self, action_type: str, context: dict[str, Any]) -> DetectorResult:
        allow = not context.get("flagged")
        return DetectorResult(allow=allow, confidence=1.0, labels=["secret"], reason="test")


def test_a_detector_block_raises_before_anything_is_sent(door: Door) -> None:
    _detectors.register_detector(_RefuseFlagged())
    error = caught(lambda: door.sign({"flagged": True}))
    assert isinstance(error, DetectorBlockedError) and door.sent == []
    door.sign({"flagged": False})
    assert len(door.sent) == 1


def test_one_blocked_action_stops_the_whole_batch(monkeypatch) -> None:
    door = Door("batch", monkeypatch)
    _detectors.register_detector(_RefuseFlagged())
    actions = [
        {"action_type": "api:call", "context": {"flagged": False}},
        {"action_type": "api:call", "context": {"flagged": True}},
    ]
    error = caught(lambda: make_agent().sign_batch(actions))
    assert isinstance(error, DetectorBlockedError) and door.sent == []


def test_a_before_hook_redacts_what_is_sent(door: Door) -> None:
    hooks.register_before("*", lambda action, ctx: {**ctx, "prompt": "[redacted]"})
    door.sign({"prompt": "secret-token"})
    assert door.sent[0]["context"]["prompt"] == "[redacted]"
    assert len(door.requests) == 1
    assert "secret-token" not in json.dumps(door.requests)


def test_a_context_schema_is_enforced_before_anything_is_sent(door: Door) -> None:
    error = caught(lambda: door.sign({"user_id": 7}, context_schema=SCHEMA))
    assert isinstance(error, AsqavValidationError) and door.sent == []
    error = caught(lambda: door.sign({"user_id": "u1"}, context_schema=SCHEMA))
    assert error is None and door.sent[0]["context"]["user_id"] == "u1"


def test_the_after_hook_gets_the_complete_receipt_once(door: Door) -> None:
    seen: list[Any] = []
    hooks.register_after("*", seen.append)
    returned = door.sign({"x": 1})
    assert seen == [returned]
    receipt = seen[0]
    assert (receipt.compliance_mode, receipt.receipt_type) == (True, "protectmcp:decision")
    assert (receipt.payload, receipt.anchors) == (_answer()["payload"], _answer()["anchors"])


def test_each_hook_runs_once_before_and_after_the_call(door: Door) -> None:
    def redact(action: str, ctx: dict[str, Any]) -> dict[str, Any]:
        door.events.append(("before", action))
        return {**ctx, "prompt": "[redacted]"}

    hooks.register_before("*", redact)
    hooks.register_after("*", lambda r: door.events.append(("after", r.signature_id)))
    door.sign({"prompt": "secret-token"})
    assert [name for name, _ in door.events] == ["before", "send", "after"]
    before, send, after = door.events
    assert (before[1], after[1]) == ("api:call", "sig_1")
    assert "[redacted]" in send[1] and "secret-token" not in send[1]


#: Each batch of two runs both before hooks, in input order
BEFORE = [("before", "one"), ("before", "two")]


def _batch_with_hooks(monkeypatch, answer: dict[str, Any]) -> tuple[Any, list[tuple[str, str]]]:
    """Sign actions one and two and return the error and the hook calls."""
    monkeypatch.setattr(_transport, "_post", lambda path, body: answer)
    seen: list[tuple[str, str]] = []
    for action in ("one", "two"):
        hooks.register_before(action, lambda a, ctx: seen.append(("before", a)) or ctx)
        hooks.register_after(action, lambda r, a=action: seen.append((a, r.signature_id)))
    actions = [{"action_type": "one"}, {"action_type": "two"}]
    return caught(lambda: make_agent().sign_batch(actions)), seen


def test_each_batch_hook_gets_the_receipt_of_its_own_action(monkeypatch) -> None:
    error, seen = _batch_with_hooks(monkeypatch, {"signatures": [None, _answer(2)]})
    assert error is None and seen == [*BEFORE, ("two", "sig_2")]


@pytest.mark.parametrize("numbers", [[], [2], [1, 2, 3]], ids=["empty", "short", "long"])
def test_a_batch_answer_of_another_length_reaches_no_hook(monkeypatch, numbers) -> None:
    error, seen = _batch_with_hooks(monkeypatch, {"signatures": [_answer(n) for n in numbers]})
    assert isinstance(error, AsqavResponseError) and seen == BEFORE


def test_a_batch_answer_without_signatures_reaches_no_hook(monkeypatch) -> None:
    error, seen = _batch_with_hooks(monkeypatch, {})
    assert isinstance(error, AsqavResponseError) and seen == BEFORE


def test_negctl_a_batch_where_every_sign_failed_is_no_error(monkeypatch) -> None:
    error, seen = _batch_with_hooks(monkeypatch, {"signatures": [None, None]})
    assert error is None and seen == BEFORE
