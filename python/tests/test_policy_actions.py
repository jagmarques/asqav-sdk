"""Policy creation and preflight agree on the actions the API accepts."""

from unittest.mock import AsyncMock, patch

import pytest
from click import unstyle
from typer.testing import CliRunner

from asqav._sdk_constants import SDK_CONSTANTS
from asqav.async_client import AsyncAgent
from asqav.cli import app
from asqav.client import Agent

CREATE = ["policies", "create"]
AGENT = ("policy-agent", "agent", "public", "key", "ml-dsa-65", [], 1.0)


async def preflights(policy):
    responses = [{"revoked": False, "suspended": False}, [policy]]
    with patch("asqav.client._transport._get", side_effect=responses):
        sync = Agent(*AGENT).preflight("data:read")
    with patch("asqav.async_client._async_get", AsyncMock(side_effect=responses)):
        asynchronous = await AsyncAgent(*AGENT).preflight("data:read")
    return sync, asynchronous


def create(action):
    with patch("asqav.cli._init_sdk"), patch(
        "asqav.client._transport._post", return_value={"id": "p"}
    ) as post:
        result = CliRunner().invoke(app, [*CREATE, "--name", "test", "--action", action])
    return result, post


@pytest.mark.asyncio
async def test_cli_policy_round_trip():
    help_text = CliRunner().invoke(app, [*CREATE, "--help"], terminal_width=160)
    assert help_text.exit_code == 0
    actions = SDK_CONSTANTS["POLICY_ACTIONS"]
    assert set(actions) == {"alert", "block", "block_and_alert", "suspend_agent"}
    assert set(SDK_CONSTANTS["BLOCK_POLICY_ACTIONS"]) == {"block", "block_and_alert"}
    help_line = " ".join(unstyle(help_text.output).replace("│", " ").split())
    assert f"One of: {', '.join(actions)}." in help_line
    assert "log," not in help_line
    for action in actions:
        result, post = create(action)
        assert result.exit_code == 0, result.output
        post.assert_called_once()
        route, policy = post.call_args.args
        assert route == "/policies"
        assert policy["action"] == action
        for verdict in await preflights(policy):
            assert verdict.checks_complete
            assert verdict.cleared is (action not in SDK_CONSTANTS["BLOCK_POLICY_ACTIONS"])
            assert verdict.policy_allowed is verdict.cleared


@pytest.mark.parametrize("action", ["log", "unknown"])
def test_NEGCTL_cli_rejects_unsupported_action_before_post(action):
    result, post = create(action)
    assert result.exit_code == 2, result.output
    assert "--action" in unstyle(result.output)
    post.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize("active", [True, False])
async def test_unknown_policy_is_not_clearance(active):
    row = {"action": "unknown", "action_pattern": "*", "is_active": active}
    sync, asynchronous = await preflights(row)
    assert not sync.checks_complete and not sync.cleared
    assert not asynchronous.checks_complete and not asynchronous.cleared
    for verdict in (sync, asynchronous):
        assert "policy check failed" in verdict.explanation


@pytest.mark.asyncio
@pytest.mark.parametrize("change", [{"is_active": 1}, {"action_pattern": " "}, {"action": []}])
async def test_malformed_policy_does_not_clear(change):
    row = {"action": "alert", "action_pattern": "*", "is_active": True, **change}
    for verdict in await preflights(row):
        assert not verdict.checks_complete and not verdict.cleared
        assert "policy check failed" in verdict.explanation


@pytest.mark.asyncio
async def test_shared_policy_lists_drive_both_python_clients():
    actions = SDK_CONSTANTS["POLICY_ACTIONS"]
    blocks = SDK_CONSTANTS["BLOCK_POLICY_ACTIONS"]
    try:
        actions.append("synthetic_action")
        blocks.append("synthetic_action")
        row = {"action": "synthetic_action", "action_pattern": "*", "is_active": True}
        for verdict in await preflights(row):
            assert verdict.checks_complete and not verdict.policy_allowed
    finally:
        actions.remove("synthetic_action")
        blocks.remove("synthetic_action")
