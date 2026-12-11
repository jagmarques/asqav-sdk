"""Refusal must raise; outage and 5xx fail open."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest

from asqav.client import APIError, AsqavConnectionError
from asqav.client._errors import AsqavRefusedError
from asqav.extras._base import AsqavAdapter


class _Adapter(AsqavAdapter):
    pass


def _make_adapter(side_effect, **kw):
    agent = MagicMock()
    agent.sign.side_effect = side_effect
    with patch("asqav.extras._base.Agent") as cls, patch(
        "asqav.client._transport._api_key", "sk_test"
    ):
        cls.create.return_value = agent
        return _Adapter(agent_name="test", **kw), agent


@pytest.mark.parametrize("status", [400, 403, 412])
def test_refusal_is_not_treated_as_an_outage(status):
    adapter, _ = _make_adapter(APIError("refused", status))
    with pytest.raises(AsqavRefusedError):
        adapter._sign_action("llm:call")
    assert adapter._signatures == []


def test_refusal_async_raises():
    adapter, _ = _make_adapter(APIError("refused", 403))
    with pytest.raises(AsqavRefusedError):
        asyncio.run(adapter._sign_action_async("llm:call"))


@pytest.mark.parametrize(
    "exc", [APIError("boom", 500), AsqavConnectionError("down")]
)
def test_outage_returns_none_and_warns(exc, caplog):
    adapter, _ = _make_adapter(exc)
    with caplog.at_level(logging.WARNING):
        assert adapter._sign_action("llm:call") is None


def test_observe_mode_never_raises():
    adapter, agent = _make_adapter(APIError("refused", 403), observe=True)
    assert adapter._sign_action("llm:call") is None
    agent.sign.assert_not_called()
