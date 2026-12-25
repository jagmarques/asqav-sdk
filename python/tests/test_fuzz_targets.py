# Copyright 2026 Asqav
# SPDX-License-Identifier: Apache-2.0
"""A short seeded fuzz run of the server answers."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests import fuzz_targets

SEED = 1224


def test_short_run_has_no_findings():
    result = fuzz_targets.fuzz("server-answers", SEED, runs=4000)
    assert result["runs"] == 4000
    assert list(result["findings"]) == []


@pytest.mark.parametrize(
    "vector, member, signed",
    [
        ("aerf-01-genesis", "action", True),
        ("aerf-01-genesis", "signature", False),
        ("acta-01-genesis", "payload", True),
        ("pipelock-ev2-01-proxy-decision", "payload", True),
        ("authproof-01-genesis-real-sdk", "signature", False),
    ],
)
def test_negctl_signed_only(monkeypatch, vector, member, signed):
    # NEGCTL: a planted verifier that answers verified to a changed receipt.
    # Only a change in the signed part is a finding.
    # Short name: the push gate reads no failure under a long test title
    target = fuzz_targets.Receipts()
    source = next(i for n, _f, i in target.rows if n == vector)
    receipt = {**source[0], member: {"changed": 1}}
    case = {
        "vector": vector,
        "slot": 0,
        "inputs": [receipt, *source[1:]],
        "engine": "oracle",
    }
    monkeypatch.setattr(
        fuzz_targets.runner, "verify_inputs", lambda *_a: SimpleNamespace(verdict="verified")
    )
    try:
        seen = target.run(case)
    except fuzz_targets.Finding as found:
        seen = f"finding: {found}"
    finding = f"finding: changed receipt answered verified: {vector}"
    assert seen == (finding if signed else "oracle verified")


def test_negctl_a_verifier_that_passes_everything_is_found(monkeypatch):
    # NEGCTL: the same run as the clean one, with both verifiers answering verified
    monkeypatch.setattr(
        fuzz_targets.runner, "verify_inputs", lambda *_a: SimpleNamespace(verdict="verified")
    )
    monkeypatch.setattr(
        fuzz_targets.verify_receipt, "run_structured", lambda *_a, **_k: {"verdict": "verified"}
    )
    result = fuzz_targets.fuzz("receipts", SEED, runs=200)
    assert [key for key in result["findings"] if "changed receipt answered verified" in key]


def _test_functions(source: str) -> list[str]:
    nodes = ast.walk(ast.parse(source))
    found = (n for n in nodes if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)))
    return [n.name for n in found if n.name.lower().startswith("test")]


def test_negctl_the_fuzz_library_holds_no_test_of_its_own():
    # NEGCTL: a planted test in the library must be seen
    source = Path(fuzz_targets.__file__).read_text(encoding="utf-8")
    assert _test_functions(source) == []
    assert _test_functions(source + "\n\ndef test_planted():\n    pass\n") == ["test_planted"]
