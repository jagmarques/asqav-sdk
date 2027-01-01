"""Every tool a release build installs is pinned by its hash."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
PUBLISH = ROOT / ".github" / "workflows" / "publish.yml"
REQUIREMENTS = ROOT / "tools" / "publish-build-requirements.txt"
UPLOAD_REQUIREMENTS = ROOT / "tools" / "pypi-upload-requirements.txt"
UV_VERSION = re.compile(r"^uv==([\d.]+) ", re.MULTILINE)
PINNED = re.compile(r"[\w.-]+==[\w.]+(?: --hash=sha256:[0-9a-f]{64})+")


def _runs(job: str) -> list[str]:
    steps = yaml.safe_load(PUBLISH.read_text())["jobs"][job]["steps"]
    text = "\n".join(s.get("run", "") for s in steps).replace("\\\n", " ")
    return [" ".join(line.split()) for line in text.splitlines()]


@pytest.mark.parametrize(
    "job, requirements",
    [("build-python", REQUIREMENTS), ("publish-python", UPLOAD_REQUIREMENTS)],
)
def test_python_release_installs_only_hashed_tools(job: str, requirements: Path) -> None:
    installs = [line for line in _runs(job) if "pip install" in line]
    assert installs, "the Python release installs no build tool"
    for line in installs:
        assert "--require-hashes" in line and "--no-deps" in line, line
        assert "--only-binary=:all:" in line and line.endswith(requirements.name), line


def test_both_python_jobs_run_the_same_uv() -> None:
    versions = [UV_VERSION.findall(p.read_text()) for p in (REQUIREMENTS, UPLOAD_REQUIREMENTS)]
    assert len(versions[0]) == 1 and versions[0] == versions[1]


def test_python_release_builds_without_fetching_a_backend() -> None:
    builds = [line for line in _runs("build-python") if "-m build" in line]
    assert not [line for line in _runs("publish-python") if "build" in line]
    assert builds == ["python -m build --no-isolation"]


@pytest.mark.parametrize("requirements", [REQUIREMENTS, UPLOAD_REQUIREMENTS])
def test_every_python_release_requirement_has_a_hash(requirements: Path) -> None:
    assert requirements.is_file(), "no locked requirements"
    text = requirements.read_text().replace("\\\n", " ")
    lines = [" ".join(x.split()) for x in text.splitlines() if x and not x.startswith("#")]
    assert lines and [x for x in lines if not PINNED.fullmatch(x)] == []


def test_python_release_writes_its_sbom_with_the_hashed_uv() -> None:
    # setup-uv trusts a fetched manifest for a uv newer than its own list
    assert "astral-sh/setup-uv" not in PUBLISH.read_text()
    assert re.search(r"^uv==", REQUIREMENTS.read_text(), re.MULTILINE), "uv has no hash"
    runs = _runs("build-python")
    (install,) = [i for i, line in enumerate(runs) if REQUIREMENTS.name in line]
    (export,) = [i for i, line in enumerate(runs) if line.startswith("uv export")]
    assert install < export


def test_typescript_release_installs_npm_only_from_a_checked_tarball() -> None:
    runs = _runs("publish-typescript")
    installs = [line for line in runs if line.startswith("npm install")]
    assert installs == ['npm install -g "$tarball"']
    checks = [i for i, line in enumerate(runs) if "openssl dgst -sha512" in line]
    assert checks and checks[0] < runs.index(installs[0])
