"""Refusal must raise; outage and 5xx fail open."""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest

from asqav import _sdk_constants, client
from asqav.client import APIError, AsqavConnectionError
from asqav.extras._base import AsqavAdapter


SPEC_REFUSALS = (400, 403, 412)
HTTP_ERRORS = range(400, 600)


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


def test_refusal_status_codes_pinned_to_spec():
    assert set(_sdk_constants.REFUSAL_STATUS_CODES) == set(SPEC_REFUSALS)


def test_http_errors_preserve_the_boundary_between_refusal_and_outage(caplog):
    adapter, agent = _make_adapter(None)
    for status in HTTP_ERRORS:
        caplog.clear()
        agent.sign.side_effect = APIError("sign failed", status)
        if status in SPEC_REFUSALS:
            with pytest.raises(APIError) as error:
                adapter._sign_action("llm:call")
            assert isinstance(error.value, client.AsqavRefusedError)
            assert error.value.status_code == status
        else:
            assert adapter._sign_action("llm:call") is None
            assert any("fail-open" in entry.getMessage() for entry in caplog.records), status
    assert adapter._signatures == []


@pytest.mark.parametrize("status", SPEC_REFUSALS)
def test_refusal_is_not_treated_as_an_outage(status):
    adapter, _ = _make_adapter(APIError("refused", status))
    with pytest.raises(client.AsqavRefusedError):
        adapter._sign_action("llm:call")
    assert adapter._signatures == []


def test_refusal_async_raises():
    adapter, _ = _make_adapter(APIError("refused", 403))
    with pytest.raises(client.AsqavRefusedError):
        asyncio.run(adapter._sign_action_async("llm:call"))


@pytest.mark.parametrize(
    "exc", [APIError("boom", 500), AsqavConnectionError("down")]
)
def test_outage_returns_none_and_warns(exc, caplog):
    refused = APIError("refused", 400)
    adapter, _ = _make_adapter([exc, refused])
    with caplog.at_level(logging.WARNING):
        assert adapter._sign_action("llm:call") is None
    assert any(
        "fail-open" in record.getMessage() for record in caplog.records
    ), caplog.records
    caplog.clear()
    with pytest.raises(APIError) as error:
        adapter._sign_action("llm:call")
    assert isinstance(error.value, client.AsqavRefusedError)
    assert error.value.__cause__ is refused
    assert not any("fail-open" in record.getMessage() for record in caplog.records)


def test_observe_mode_never_raises():
    refused = APIError("refused", 403)
    adapter, agent = _make_adapter(refused, observe=True)
    assert adapter._sign_action("llm:call") is None
    agent.sign.assert_not_called()
    active, signer = _make_adapter(refused)
    with pytest.raises(APIError) as error:
        active._sign_action("llm:call")
    signer.sign.assert_called_once()
    assert isinstance(error.value, client.AsqavRefusedError)
    assert error.value.status_code == refused.status_code


def test_NEGCTL_refusal_with_a_result_is_never_an_outage():
    adapter, _ = _make_adapter(APIError("refused", 403))
    refusal = None
    try:
        adapter._sign_action("llm:call", result={"done": True})
    except APIError as exc:
        refusal = exc
    assert refusal is not None, "cloud refusal was swallowed"
    from asqav.client import AsqavRefusedError

    assert isinstance(refusal, AsqavRefusedError)
    assert refusal.status_code == 403
    assert adapter._signatures == []


def test_outage_preserves_result_without_a_signature():
    refused = APIError("refused", 412)
    adapter, _ = _make_adapter([refused, APIError("unavailable", 503)])
    result = {"done": True}
    with pytest.raises(APIError) as error:
        adapter._sign_action("llm:call", result=result)
    assert isinstance(error.value, client.AsqavRefusedError)
    assert error.value.__cause__ is refused
    assert adapter._sign_action("llm:call", result=result) is None
    assert result == {"done": True}
    assert adapter._signatures == []
