"""README tier table must match the integrations' real blocking power."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

COUNT = r"Only (\d+) of the (\d+) can actually stop"
README = Path(__file__).resolve().parents[2] / "README.md"


def _tier_rows():
    rows = []
    in_table = False
    for line in README.read_text(encoding="utf-8").splitlines():
        if line.startswith("| Integration |"):
            in_table = True
            continue
        if in_table:
            if not line.startswith("|"):
                break
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if len(cells) == 3 and cells[0] != "---":
                rows.append(cells)
    return rows


def test_claude_code_row_is_detectable():
    row = next(r for r in _tier_rows() if r[0] == "asqav-claude-code")
    assert row[2] == "Detectable", "incorrect Claude Code tier"


def test_stated_stopping_count_matches_table():
    rows = _tier_rows()
    stopping = sum(1 for r in rows if r[2] in ("Strong", "Bounded"))
    m = re.search(COUNT, README.read_text(encoding="utf-8"))
    assert m, "count sentence missing"
    assert int(m.group(1)) == stopping, "incorrect stopping count"
    assert int(m.group(2)) == len(rows), "incorrect total count"


def test_sdk_pretool_hook_row_is_strong():
    assert any(r[2] == "Strong" and "pretool" in r[0] for r in _tier_rows())


def test_NEGCTL_incorrect_tier_and_stopping_counts(tmp_path, monkeypatch):
    text = README.read_text(encoding="utf-8")
    wrong_tier, changes = re.subn(
        r"(?m)^(\| asqav-claude-code \| [^|\n]+ \| )Detectable( \|)$",
        r"\1Strong\2",
        text,
    )
    assert changes == 1, "expected one Detectable Claude Code row"
    counts = re.search(COUNT, text)
    assert counts is not None, "count sentence missing"
    fixture = tmp_path / "README.md"
    monkeypatch.setattr(sys.modules[__name__], "README", fixture)
    fixture.write_text(wrong_tier, encoding="utf-8")
    assert any(r[0] == "asqav-claude-code" and r[2] == "Strong" for r in _tier_rows())
    with pytest.raises(AssertionError, match="^incorrect Claude Code tier"):
        test_claude_code_row_is_detectable()
    for group, kind in ((1, "stopping"), (2, "total")):
        start, end = counts.span(group)
        wrong = text[:start] + str(int(counts[group]) + 1) + text[end:]
        fixture.write_text(wrong, encoding="utf-8")
        with pytest.raises(AssertionError, match=f"^incorrect {kind} count"):
            test_stated_stopping_count_matches_table()
