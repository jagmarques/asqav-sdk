"""Preflight reads policy rules the way the API does: whole-text globs."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from asqav.async_client import AsyncAgent
from asqav.client import Agent

TABLE = Path(__file__).resolve().parents[2] / "contracts" / "policy-rule-match.json"
CASES = json.loads(TABLE.read_text(encoding="utf-8"))["cases"]
AGENT = {
    "agent_id": "agent_test",
    "name": "test-agent",
    "public_key": "pk",
    "key_id": "key_test",
    "algorithm": "ml-dsa-65",
    "capabilities": [],
    "created_at": 1700000000.0,
}
every_case = pytest.mark.parametrize(
    "case", CASES, ids=[ascii(c["rule"] + " on " + c["action"]) for c in CASES]
)


def answers(rule: str) -> list:
    policy = {"is_active": True, "action_pattern": rule, "action": "block", "name": "rule"}
    return [{"revoked": False, "suspended": False}, [policy]]


def check(result, case: dict) -> None:
    assert result.checks_complete is True
    assert result.cleared is case["cleared"]
    assert result.policy_allowed is case["cleared"]


def test_table_never_clears_what_the_api_blocks():
    assert CASES
    assert not [c for c in CASES if c["server_blocks"] and c["cleared"]]


@every_case
def test_sync_preflight(case):
    with patch("asqav.client._transport._get", side_effect=answers(case["rule"])):
        check(Agent(**AGENT).preflight(case["action"]), case)


@every_case
@pytest.mark.asyncio
async def test_async_preflight(case):
    get = AsyncMock(side_effect=answers(case["rule"]))
    with patch("asqav.async_client._async_get", get):
        check(await AsyncAgent(**AGENT).preflight(case["action"]), case)


def test_negctl_a_rule_that_covers_the_action_blocks():
    # NEGCTL: a block rule that matches must never read as cleared
    with patch("asqav.client._transport._get", side_effect=answers("data:*")):
        result = Agent(**AGENT).preflight("data:read")
    assert result.checks_complete is True
    assert result.cleared is False
    assert result.policy_allowed is False
