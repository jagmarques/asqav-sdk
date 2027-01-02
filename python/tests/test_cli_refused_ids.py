"""A CLI id that is no path segment ends in one line, with no request."""

from __future__ import annotations

import re
from collections.abc import Iterator
from pathlib import Path

import click
import pytest
import typer
from typer.testing import CliRunner

from asqav.cli import app
from asqav.client import _transport
from tests._security_helpers import HTTPS_BASE, Resp, isolate_transport, patch_opener

OUT = "{out}"

#: Every id that becomes part of a request path, and a call that misuses it
PATH_IDS = {
    "verify signature_id": ["verify", ".."],
    "sign agent_id": ["sign", "--agent-id", "..", "--action-type", "t"],
    "replay session_id": ["replay", "agt_1", ".."],
    "replay-verify session_id": ["replay-verify", "agt_1", ".."],
    "preflight agent_id": ["preflight", "..", "data:read"],
    "approve session_id": ["approve", "..", "ent_1"],
    "agents revoke agent_id": ["agents", "revoke", ".."],
    "sessions end session_id": ["sessions", "end", ".."],
    "policies delete policy_id": ["policies", "delete", ".."],
    "webhooks delete webhook_id": ["webhooks", "delete", ".."],
    "budget check agent_id": [
        "budget", "check", "--agent-id", "..", "--limit", "5", "--estimated-cost", "1",
    ],
    "budget record agent_id": [
        "budget", "record", "--agent-id", "..", "--action", "t", "--actual-cost", "1",
        "--limit", "5",
    ],
    "payloads erase signature_id": ["payloads", "erase", "..", "--yes"],
    "org halt org_id": ["org", "halt", "..", "--yes"],
    "org resume org_id": ["org", "resume", ".."],
    "org set-compliance-strict org_id": ["org", "set-compliance-strict", "..", "--enable"],
    "keys revoke key_id": ["keys", "revoke", "..", "--yes"],
    "compliance export session": [
        "compliance", "export", "--session", "..", "--framework", "eu_ai_act", "-o", OUT,
    ],
    "compliance download report_id": ["compliance", "download", "..", "-o", OUT],
}

#: Ids that travel in a body or a query, or only label the output
OTHER_IDS = {
    "sign action_id",
    "sign iteration_id",
    "sign issuer_id",
    "sign session_id",
    "replay agent_id",
    "replay-verify agent_id",
    "approve entity_id",
    "sessions list agent_id",
    "audit-pack export organization_id",
    "archive sync agent_id",
    "keys create organization_id",
    "compliance report agent_id",
}


def _id_params(command: click.Command, words: tuple[str, ...] = ()) -> Iterator[str]:
    for name, child in getattr(command, "commands", {}).items():
        yield from _id_params(child, (*words, name))
    for param in command.params:
        if param.name and (param.name.endswith("_id") or param.name == "session"):
            yield " ".join((*words, param.name))


def test_every_id_of_the_cli_is_listed_here() -> None:
    assert set(_id_params(typer.main.get_command(app))) == OTHER_IDS | set(PATH_IDS)


@pytest.mark.parametrize("argv", PATH_IDS.values(), ids=PATH_IDS)
def test_a_refused_id_ends_in_one_line_and_sends_nothing(
    monkeypatch, tmp_path: Path, argv: list[str]
) -> None:
    isolate_transport(monkeypatch)
    monkeypatch.setattr(_transport, "_HTTPX_AVAILABLE", False)
    opened = patch_opener(monkeypatch, lambda request: Resp())
    out = tmp_path / "out.json"
    env = {
        "ASQAV_API_KEY": "sk_test",
        "ASQAV_SESSION_TOKEN": "jwt_admin",
        "ASQAV_API_URL": HTTPS_BASE,
    }
    words = [str(out) if word == OUT else word for word in argv]
    result = CliRunner().invoke(app, words, env=env)
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert result.exit_code == 1
    assert result.output.count("\n") == 1, result.output
    assert re.match(r"Error.*refusing path identifier '\.\.'", result.output), result.output
    assert opened == []
    assert not out.exists()


def test_a_log_line_with_a_refused_id_fails_and_the_rest_is_read(
    monkeypatch, tmp_path: Path
) -> None:
    isolate_transport(monkeypatch)
    monkeypatch.setattr(_transport, "_HTTPX_AVAILABLE", False)
    monkeypatch.setattr(_transport, "_api_base", HTTPS_BASE)
    opened = patch_opener(monkeypatch, lambda request: Resp())
    log = tmp_path / "log.jsonl"
    ids = ["..", ".", "sig_ok"]
    log.write_text("".join(f'{{"signature_id": "{one}"}}\n' for one in ids))
    result = CliRunner().invoke(app, ["verify-litellm-log", str(log)])
    assert isinstance(result.exception, SystemExit), repr(result.exception)
    assert result.exit_code == 1
    assert "verified 0/3" in result.output
    assert result.output.count("refusing path identifier") == 2, result.output
    assert opened == [f"{HTTPS_BASE}/verify/sig_ok"]
