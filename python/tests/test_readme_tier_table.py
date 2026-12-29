"""README tier table must match the integrations' real blocking power."""

from __future__ import annotations

import re
from pathlib import Path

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


def test_NEGCTL_claude_code_row_is_detectable():
    row = next(r for r in _tier_rows() if r[0] == "asqav-claude-code")
    assert row[2] == "Detectable"


def test_stated_stopping_count_matches_table():
    rows = _tier_rows()
    stopping = sum(1 for r in rows if r[2] in ("Strong", "Bounded"))
    pat = r"Only (\d+) of the (\d+) can actually stop"
    m = re.search(pat, README.read_text())
    assert m, "count sentence missing"
    assert int(m.group(1)) == stopping
    assert int(m.group(2)) == len(rows)


def test_sdk_pretool_hook_row_is_strong():
    assert any(r[2] == "Strong" and "pretool" in r[0] for r in _tier_rows())
