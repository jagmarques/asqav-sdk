"""Validate list responses and required agent fields."""

from unittest.mock import patch

import pytest

import asqav
from asqav.client import _transport
from asqav.client._errors import RESPONSE_ERROR_DOCS_URL

ROW = {"agent_id": "agent-a", "name": "Demo"}


@pytest.mark.parametrize(
    "data",
    [
        None,
        False,
        7,
        "",
        "text",
        {"agents": None},
        {"agents": False},
        {"agents": 7},
        {"agents": ""},
        {"agents": {}},
        {"agents": "text"},
        {"agents": {"first": ROW}},
    ],
)
def test_NEGCTL_list_agents_rejects_malformed_envelopes(data: object) -> None:
    for valid in ([], {"agents": []}, {}, {"x": 1}):
        with patch.object(_transport, "_get", return_value=valid):
            assert asqav.list_agents() == []
    with patch.object(_transport, "_get", return_value=data):
        result: object
        try:
            result = asqav.list_agents()
        except (asqav.AsqavResponseError, AttributeError, TypeError) as error:
            result = error
    assert isinstance(result, asqav.AsqavResponseError)
    assert result.docs_url == RESPONSE_ERROR_DOCS_URL


@pytest.mark.parametrize("field", ["agent_id", "name"])
@pytest.mark.parametrize("value", [None, False, 7, [], {}])
def test_NEGCTL_list_agents_rejects_non_text_fields(field: str, value: object) -> None:
    for valid in ([ROW], {"agents": [ROW]}):
        with patch.object(_transport, "_get", return_value=valid):
            (agent,) = asqav.list_agents()
        assert agent.agent_id == ROW["agent_id"]
        assert agent.name == ROW["name"]
    rows = [ROW, {**ROW, field: value}]
    with patch.object(_transport, "_get", return_value={"agents": rows}) as get:
        result: object
        try:
            result = asqav.list_agents()
        except asqav.AsqavResponseError as error:
            result = error
    get.assert_called_once_with("/agents")
    assert isinstance(result, asqav.AsqavResponseError)
    assert field in str(result)
    assert result.docs_url == RESPONSE_ERROR_DOCS_URL


@pytest.mark.parametrize("row", [None, [], {"name": "Demo"}, {"agent_id": "agent-a"}])
def test_NEGCTL_list_agents_rejects_incomplete_rows(row: object) -> None:
    with patch.object(_transport, "_get", return_value=[row]):
        result: object
        try:
            result = asqav.list_agents()
        except (asqav.AsqavResponseError, TypeError, KeyError) as error:
            result = error
    assert isinstance(result, asqav.AsqavResponseError)
    assert result.docs_url == RESPONSE_ERROR_DOCS_URL
