"""A receipt with a lone surrogate gets a verdict, not a UnicodeEncodeError."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from asqav.verifier import verify_receipt as vr
from asqav.verifier.oracle import ADAPTERS, verify

_VECTOR = (
    Path(__file__).resolve().parents[2]
    / "verifier"
    / "conformance-vectors"
    / "asqav-01-genesis-permit"
)
LONE = ["a\ud800b", "a\udc00b"]
PLACES = ["value", "member name"]


def _load(name: str) -> dict:
    return json.loads((_VECTOR / name).read_text(encoding="utf-8"))


def _changed(text: str, place: str) -> dict:
    doc = _load("receipt.json")
    doc["payload"]["note"] = text if place == "value" else [[{text: 1}]]
    return doc


def _outcome(doc: dict, **kwargs) -> tuple[str, str]:
    try:
        result = verify(doc, ADAPTERS, _load("jwks.json"), **kwargs)
    except UnicodeEncodeError as exc:
        return "raised", type(exc).__name__
    return result.verdict, result.axes[0].note


@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("text", LONE)
@pytest.mark.parametrize("part", ["receipt", "predecessor"])
def test_oracle_reports_a_lone_surrogate(part: str, text: str, place: str) -> None:
    changed = _changed(text, place)
    if part == "receipt":
        verdict, note = _outcome(changed)
    else:
        verdict, note = _outcome(_load("receipt.json"), predecessor=changed)
    assert verdict == "unverified"
    assert "lone surrogate" in note


@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("text", LONE)
def test_command_reports_a_lone_surrogate(tmp_path, monkeypatch, capsys, text, place) -> None:
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps(_changed(text, place)), encoding="utf-8")
    argv = ["verify_receipt", "--receipt", str(receipt), "--jwks", str(_VECTOR / "jwks.json")]
    monkeypatch.setattr(sys, "argv", [*argv, "--offline"])
    try:
        code: int | str = vr.main()
    except UnicodeEncodeError as exc:
        code = type(exc).__name__
    assert code == 2
    assert "lone surrogate" in capsys.readouterr().out


@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("text", LONE)
def test_structured_run_reports_a_lone_surrogate(text: str, place: str) -> None:
    try:
        result = vr.run_structured(_changed(text, place), _load("jwks.json"))
    except UnicodeEncodeError as exc:
        result = {"verdict": type(exc).__name__, "axes": []}
    assert result["verdict"] == "unverified"
    assert "lone surrogate" in result["axes"][0]["note"]
    # NEGCTL: a full pair is not refused
    doc = json.loads('{"\\ud83d\\ude00": ["\\ud83d\\ude00"]}')
    assert vr._scan_shape(doc) is None
