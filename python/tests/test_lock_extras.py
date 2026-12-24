"""Verify python/uv.lock covers all declared optional extras (asqav/1437)."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[2]
PYTHON_DIR = ROOT / "python"
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"


def declared_non_empty_extras(pyproject_path: Path) -> set[str]:
    data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
    opt = data.get("project", {}).get("optional-dependencies", {})
    return {name for name, deps in opt.items() if deps}


def assert_lock_covers_extras(pyproject_path: Path, lock_text: str) -> None:
    missing = sorted(
        extra
        for extra in declared_non_empty_extras(pyproject_path)
        if f"extra == '{extra}'" not in lock_text and f'extra == "{extra}"' not in lock_text
    )
    assert not missing, f"uv.lock missing declared optional extras: {missing}"


def test_uv_lock_covers_all_declared_non_empty_extras() -> None:
    lock_text = (PYTHON_DIR / "uv.lock").read_text(encoding="utf-8")
    assert_lock_covers_extras(PYTHON_DIR / "pyproject.toml", lock_text)


def test_negctl_removed_extra_fails_lock_completeness() -> None:
    # NEGCTL: a lock that lost one declared extra is refused, naming that extra
    lock_text = (PYTHON_DIR / "uv.lock").read_text(encoding="utf-8")
    tampered = re.sub(r"extra == 'crewai'", "extra == 'removed'", lock_text)
    assert tampered != lock_text
    with pytest.raises(AssertionError, match="crewai"):
        assert_lock_covers_extras(PYTHON_DIR / "pyproject.toml", tampered)


def test_ci_yml_enforces_offline_uv_lock_check() -> None:
    text = CI_WORKFLOW.read_text(encoding="utf-8")
    assert "astral-sh/setup-uv@" in text, "ci.yml must install uv via pinned astral-sh/setup-uv"
    assert "uv lock --check --offline" in text, "ci.yml must run uv lock --check --offline"


def test_uv_lock_check_offline_passes() -> None:
    uv = shutil.which("uv")
    if uv is None:
        if os.environ.get("ASQAV_REQUIRE_UV") == "1":
            pytest.fail("ASQAV_REQUIRE_UV=1 set but uv binary not found on PATH")
        pytest.skip("uv binary not installed in this matrix job (enforced by ci.yml uv-lock-check)")
    proc = subprocess.run(
        [uv, "lock", "--check", "--offline"],
        cwd=PYTHON_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
