# Copyright 2026 Asqav
# SPDX-License-Identifier: Apache-2.0
"""Receipt kinds against offline verifiers, driven by conformance/run_all.py."""
from __future__ import annotations

import importlib.util
import json
import socket
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_TOOL = _ROOT / "conformance" / "run_all.py"
_CORPUS = _ROOT / "verifier" / "conformance-vectors"

FOREIGN = ("acta", "aerf", "agentreceipts", "authproof", "pipelock-evidence-v2", "w3c-vc")
RULING = "protectmcp:lifecycle:oversight_ruling"
VERIFIER_NAMES = ("python-standalone", "python-oracle", "typescript")
KIND_NAMES = (
    "protectmcp:acknowledgment",
    "protectmcp:decision",
    "protectmcp:restraint",
    "protectmcp:lifecycle",
    "protectmcp:lifecycle:configuration_change",
    "protectmcp:lifecycle:risk_acceptance",
    RULING,
    "protectmcp:lifecycle:code_authorship",
    "protectmcp:observation",
    "protectmcp:observation:result_bound",
    "asqav ML-DSA-65",
    "asqav flat hash mode",
    *FOREIGN,
)
#: Open gaps, strict xfail below: closing one forces its removal here.
KNOWN_GAPS = {(RULING, v) for v in VERIFIER_NAMES} | {
    (k, "python-standalone") for k in ("asqav flat hash mode", *FOREIGN)
}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("network call to a live service refused")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def _load():
    assert _TOOL.is_file(), "conformance/run_all.py does not exist"
    spec = importlib.util.spec_from_file_location("conformance_run_all", _TOOL)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    pytest.importorskip("cryptography")
    pytest.importorskip("dilithium_py")
    return module


def _need(tool, verifier: str) -> None:
    if verifier == "typescript" and not tool.TS_DIST.exists():
        pytest.skip("typescript/dist is not built in this environment")


def _only(tool, monkeypatch, **verifiers) -> None:
    monkeypatch.setattr(tool, "VERIFIERS", verifiers)
    monkeypatch.setattr(tool, "missing_tools", lambda: [])


def _cells():
    for kind in KIND_NAMES:
        for verifier in VERIFIER_NAMES:
            gap = (kind, verifier) in KNOWN_GAPS
            marks = [pytest.mark.xfail(strict=True, raises=AssertionError, reason="open gap")] if gap else []
            yield pytest.param(kind, verifier, marks=marks, id=f"{kind}-{verifier}")


def test_every_registered_type_and_corpus_format_is_a_kind() -> None:
    tool = _load()
    assert [k.name for k in tool.load_kinds("all")] == list(KIND_NAMES)
    formats = {e["format"] for e in json.loads((_CORPUS / "manifest.json").read_text())}
    assert formats == {"asqav-native", *FOREIGN}


@pytest.mark.parametrize(("kind", "verifier"), _cells())
def test_verifier_accepts_a_genuine_receipt_of_the_kind(kind, verifier) -> None:
    tool = _load()
    _need(tool, verifier)
    one = tool.load_kinds(kind)[0]
    # The single-file verifier withholds "verified" until a time anchor is proven.
    want = "unanchored" if verifier == "python-standalone" else "verified"
    assert tool.VERIFIERS[verifier]([json.dumps(one.receipt)], one.keys) == [want]


@pytest.mark.parametrize("verifier", VERIFIER_NAMES)
def test_no_changed_record_is_accepted(monkeypatch, verifier) -> None:
    tool = _load()
    _need(tool, verifier)
    _only(tool, monkeypatch, **{verifier: tool.VERIFIERS[verifier]})
    kinds = tool.load_kinds("all")
    assert tool.run(kinds, 40 * len(kinds), seed=7) == []
    able = [k for k in kinds if (k.name, verifier) not in KNOWN_GAPS]
    assert [k.checked for k in able] == [{verifier: 40}] * len(able)


def test_control_a_verifier_that_skips_the_signature_is_caught(monkeypatch, capsys) -> None:
    tool = _load()
    _only(tool, monkeypatch, blind=lambda texts, keys: ["verified"] * len(texts))
    assert tool.main(["--mutations", "91", "--json"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert (result["changed_records_checked"], result["changed_records_accepted"]) == (91, 91)
    assert result["gaps"] == []


def test_control_a_verifier_that_refuses_everything_is_a_gap_not_a_pass(monkeypatch, capsys) -> None:
    tool = _load()
    _only(tool, monkeypatch, wall=lambda texts, keys: ["unverified"] * len(texts))
    assert tool.main(["--mutations", "91", "--json"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert (result["changed_records_checked"], len(result["gaps"])) == (0, 18)


def test_control_a_crash_on_a_changed_record_is_reported(monkeypatch, capsys) -> None:
    tool = _load()
    def brittle(receipt):
        if receipt != genuine:
            raise KeyError("x")
        return "verified"

    genuine = tool.load_kinds("protectmcp:decision")[0].receipt
    _only(tool, monkeypatch, brittle=lambda texts, keys: tool._python_verdicts(brittle, texts))
    assert tool.main(["--kinds", "protectmcp:decision", "--mutations", "5"]) == 1
    assert "0 accepted, 5 crashes" in capsys.readouterr().out


def test_clean_run_exits_zero_and_records_are_distinct(monkeypatch) -> None:
    tool = _load()
    texts: list[str] = []

    def exact(batch, keys):
        texts.extend(batch)
        return ["verified" if json.loads(t) == genuine else "unverified" for t in batch]

    genuine = tool.load_kinds("protectmcp:decision")[0].receipt
    _only(tool, monkeypatch, exact=exact)
    assert tool.main(["--kinds", "protectmcp:decision", "--mutations", "2500"]) == 0
    assert len(texts) == len(set(texts)) == 2501
    signatures = [json.loads(t)["signature"] for t in texts]
    assert 0 < sum(s != genuine["signature"] for s in signatures) < 2500


def test_a_missing_verifier_is_not_measured_rather_than_passed(monkeypatch, tmp_path, capsys) -> None:
    tool = _load()
    monkeypatch.setattr(tool, "TS_DIST", tmp_path / "absent.js")
    assert tool.main(["--mutations", "0"]) == 2
    err = capsys.readouterr().err
    assert "not measured" in err
    assert "missing: npm ci && npm run build" in err


def test_an_unknown_kind_is_refused() -> None:
    tool = _load()
    with pytest.raises(SystemExit, match="unknown kind 'nope'"):
        tool.load_kinds("nope")
