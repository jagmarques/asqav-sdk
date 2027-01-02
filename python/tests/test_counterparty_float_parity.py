"""The TypeScript SDK float table matches Python's values (criterion 744)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from asqav._jcs import canonical_json
from asqav.counterparty import (
    compute_envelope_hash,
    terms_digest_of,
    verify_counterparty_binding,
)

TABLE = json.loads(
    (Path(__file__).resolve().parents[2] / "verifier" / "counterparty-float-cases.json").read_text()
)
CASES = TABLE["cases"]
UNRELATED_HASH = "BwcHBwcHBwcHBwcHBwcHBwcHBwcHBwcHBwcHBwcHBwc="
#: Both spellings of negative zero and whether terms with them have a digest
NEGATIVE_ZERO_TERMS = {'{"amount":-0}': True, '{"amount":-0.0}': False}


def _payload_text(case: dict) -> str:
    if "payload_text" in case:
        return case["payload_text"]
    w, leaf = case["wrappers"], case["leaf"]
    if case["nest"] == "object":
        inner = '{"n":' * w + '{"leaf":' + leaf + "}" + "}" * w
    else:
        inner = "[" * w + leaf + "]" * w
    return '{"type":"protectmcp:decision","junk":' + inner + "}"


def _envelope(case: dict) -> dict:
    return {"payload": json.loads(_payload_text(case)), "signature": TABLE["signature"]}


def _ack(envelope_hash: str) -> dict:
    binding = {
        "scope": "envelope_minus_anchors",
        "receipt_ref": "r1",
        "envelope_hash": envelope_hash,
    }
    return {"payload": {"counterparty_binding": binding}, "signature": {"kid": "kid-B"}}


def test_table_has_hashed_and_refused_rows() -> None:
    assert any(c["envelope_hash"] for c in CASES)
    assert any(c["error"] for c in CASES)


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_expected_hash_is_python_output(case: dict) -> None:
    if case["envelope_hash"] is None:
        with pytest.raises(ValueError, match=case["error"]):
            compute_envelope_hash(_envelope(case))
    else:
        assert compute_envelope_hash(_envelope(case)) == case["envelope_hash"]


@pytest.mark.parametrize("case", CASES, ids=[c["name"] for c in CASES])
def test_binding_label_follows_the_hash(case: dict) -> None:
    claimed = case["envelope_hash"] or UNRELATED_HASH
    result = verify_counterparty_binding(_ack(claimed), _envelope(case))
    assert result.label == ("matches" if case["envelope_hash"] else "unresolved")


def _wrong_negative_zero_rows(rows: list[dict]) -> list[str]:
    hashed = {row["terms_text"]: row["terms_digest"] is not None for row in rows}
    return [text for text, wanted in NEGATIVE_ZERO_TERMS.items() if hashed.get(text) is not wanted]


def test_the_terms_table_holds_both_negative_zero_rows() -> None:
    rows = TABLE["terms_cases"]
    assert _wrong_negative_zero_rows(rows) == []
    for text in NEGATIVE_ZERO_TERMS:
        others = [row for row in rows if row["terms_text"] != text]
        assert _wrong_negative_zero_rows(others) == [text]


def test_terms_rows_are_python_output() -> None:
    for case in TABLE["terms_cases"]:
        terms = json.loads(case["terms_text"])
        if case["terms_digest"] is None:
            with pytest.raises(ValueError, match=case["error"]):
                terms_digest_of(terms)
        else:
            assert terms_digest_of(terms) == case["terms_digest"]


def test_float_repr_rows_are_python_output() -> None:
    assert TABLE["float_reprs"]
    for lexeme, expected in TABLE["float_reprs"]:
        assert canonical_json({"v": json.loads(lexeme)}).decode() == expected, lexeme
