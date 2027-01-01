"""Every tool a release build installs is pinned by its hash."""

from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
PUBLISH = ROOT / ".github" / "workflows" / "publish.yml"
REQUIREMENTS = ROOT / "tools" / "publish-build-requirements.txt"
PINNED = re.compile(r"[\w.-]+==[\w.]+(?: --hash=sha256:[0-9a-f]{64})+")


def _runs(job: str) -> list[str]:
    steps = yaml.safe_load(PUBLISH.read_text())["jobs"][job]["steps"]
    text = "\n".join(s.get("run", "") for s in steps).replace("\\\n", " ")
    return [" ".join(line.split()) for line in text.splitlines()]


def test_python_release_installs_only_hashed_tools() -> None:
    installs = [line for line in _runs("publish-python") if "pip install" in line]
    assert installs, "the Python release installs no build tool"
    for line in installs:
        assert "--require-hashes" in line and "--no-deps" in line, line


def test_python_release_builds_without_fetching_a_backend() -> None:
    builds = [line for line in _runs("publish-python") if "-m build" in line]
    assert builds == ["python -m build --no-isolation"]


def test_every_python_build_requirement_has_a_hash() -> None:
    assert REQUIREMENTS.is_file(), "no locked build requirements"
    text = REQUIREMENTS.read_text().replace("\\\n", " ")
    lines = [" ".join(x.split()) for x in text.splitlines() if x and not x.startswith("#")]
    assert lines and [x for x in lines if not PINNED.fullmatch(x)] == []


def test_python_release_writes_its_sbom_with_the_hashed_uv() -> None:
    # setup-uv trusts a fetched manifest for a uv newer than its own list
    assert "astral-sh/setup-uv" not in PUBLISH.read_text()
    assert re.search(r"^uv==", REQUIREMENTS.read_text(), re.MULTILINE), "uv has no hash"
    runs = _runs("publish-python")
    (install,) = [i for i, line in enumerate(runs) if REQUIREMENTS.name in line]
    (export,) = [i for i, line in enumerate(runs) if line.startswith("uv export")]
    assert install < export


def test_typescript_release_installs_npm_only_from_a_checked_tarball() -> None:
    runs = _runs("publish-typescript")
    installs = [line for line in runs if line.startswith("npm install")]
    assert installs == ['npm install -g "$tarball"']
    checks = [i for i, line in enumerate(runs) if "openssl dgst -sha512" in line]
    assert checks and checks[0] < runs.index(installs[0])
