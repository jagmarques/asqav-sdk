"""Every tool a release build installs is pinned by its hash."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from tests.test_publish_environments import PUBLISH_WORKFLOW

ROOT = Path(__file__).resolve().parents[2]
REQUIREMENTS = ROOT / "tools" / "publish-build-requirements.txt"
UPLOAD_REQUIREMENTS = ROOT / "tools" / "pypi-upload-requirements.txt"
UV_VERSION = re.compile(r"^uv==([\d.]+) ", re.MULTILINE)
PINNED = re.compile(r"[\w.-]+==[\w.]+(?: --hash=sha256:[0-9a-f]{64})+")
PIP_JOBS = [("build-python", REQUIREMENTS), ("publish-python", UPLOAD_REQUIREMENTS)]
NPM_INSTALL = 'npm install -g "$tarball"'


def _doc() -> dict:
    return yaml.safe_load(PUBLISH_WORKFLOW.read_text())


def _runs(doc: dict, job: str) -> list[str]:
    steps = doc["jobs"][job]["steps"]
    text = "\n".join(s.get("run", "") for s in steps).replace("\\\n", " ")
    return [" ".join(line.split()) for line in text.splitlines()]


def _step(doc: dict, job: str, part: str) -> dict:
    (step,) = [s for s in doc["jobs"][job]["steps"] if part in s.get("run", "")]
    return step


def _install_problems(doc: dict, job: str, requirements: Path) -> list[str]:
    installs = [line for line in _runs(doc, job) if "pip install" in line]
    if not installs:
        return ["the Python release installs no build tool"]
    flags = ("--require-hashes", "--no-deps", "--only-binary=:all:")
    return [
        line
        for line in installs
        if not (all(flag in line for flag in flags) and line.endswith(requirements.name))
    ]


def _hash_problems(text: str) -> list[str]:
    joined = text.replace("\\\n", " ")
    lines = [" ".join(x.split()) for x in joined.splitlines() if x and not x.startswith("#")]
    if not lines:
        return ["no locked requirement"]
    return [line for line in lines if not PINNED.fullmatch(line)]


def _uv_texts() -> list[str]:
    return [path.read_text() for path in (REQUIREMENTS, UPLOAD_REQUIREMENTS)]


def _uv_problems(texts: list[str]) -> list[str]:
    versions = [UV_VERSION.findall(text) for text in texts]
    if len(versions[0]) == 1 and versions[0] == versions[1]:
        return []
    return [f"uv versions {versions}"]


def _build_problems(doc: dict) -> list[str]:
    builds = [line for line in _runs(doc, "build-python") if "-m build" in line]
    problems = [line for line in _runs(doc, "publish-python") if "build" in line]
    if builds != ["python -m build --no-isolation"]:
        problems.append(f"builds {builds}")
    return problems


def _order_problems(runs: list[str], first: str, then: str) -> list[str]:
    """A problem unless one line with first comes before the one then line."""
    firsts = [i for i, line in enumerate(runs) if first in line]
    thens = [i for i, line in enumerate(runs) if line.startswith(then)]
    if len(firsts) == 1 and len(thens) == 1 and firsts[0] < thens[0]:
        return []
    return [f"{first} does not run once before {then}"]


def _export_problems(doc: dict) -> list[str]:
    return _order_problems(_runs(doc, "build-python"), REQUIREMENTS.name, "uv export")


def _npm_problems(doc: dict) -> list[str]:
    runs = _runs(doc, "publish-typescript")
    installs = [line for line in runs if line.startswith("npm install")]
    problems = [] if installs == [NPM_INSTALL] else [f"npm installs {installs}"]
    return problems + _order_problems(runs, "openssl dgst -sha512", "npm install")


def _release_problems(doc: dict, uv_texts: list[str]) -> list[str]:
    return (
        _uv_problems(uv_texts) + _build_problems(doc) + _export_problems(doc) + _npm_problems(doc)
    )


@pytest.mark.parametrize("job, requirements", PIP_JOBS)
def test_python_release_installs_only_hashed_tools(job: str, requirements: Path) -> None:
    assert _install_problems(_doc(), job, requirements) == []


def test_negctl_a_pip_line_without_required_hashes_is_named() -> None:
    # NEGCTL: one flag of one install line is gone
    doc = _doc()
    step = _step(doc, "build-python", "pip install")
    step["run"] = step["run"].replace("--require-hashes ", "")
    found = _install_problems(doc, "build-python", REQUIREMENTS)
    assert len(found) == 1 and "pip install" in found[0], found


def test_both_python_jobs_run_the_same_uv() -> None:
    assert _uv_problems(_uv_texts()) == []


def test_python_release_builds_without_fetching_a_backend() -> None:
    assert _build_problems(_doc()) == []


@pytest.mark.parametrize("requirements", [REQUIREMENTS, UPLOAD_REQUIREMENTS])
def test_every_python_release_requirement_has_a_hash(requirements: Path) -> None:
    assert requirements.is_file(), "no locked requirements"
    assert _hash_problems(requirements.read_text()) == []


@pytest.mark.parametrize(
    "pattern, new",
    [(r" \\\n +--hash=sha256:[0-9a-f]{64}", ""), ("==", ">=")],
    ids=["no hash", "open version"],
)
def test_negctl_a_requirement_without_its_pin_is_named(pattern: str, new: str) -> None:
    # NEGCTL: only the first requirement differs from the shipped file
    found = _hash_problems(re.sub(pattern, new, REQUIREMENTS.read_text(), count=1))
    assert len(found) == 1 and found[0].startswith("build"), found


def test_python_release_writes_its_sbom_with_the_hashed_uv() -> None:
    # setup-uv trusts a fetched manifest for a uv newer than its own list
    assert "astral-sh/setup-uv" not in PUBLISH_WORKFLOW.read_text()
    assert re.search(r"^uv==", REQUIREMENTS.read_text(), re.MULTILINE), "uv has no hash"
    assert _export_problems(_doc()) == []


def test_typescript_release_installs_npm_only_from_a_checked_tarball() -> None:
    assert _npm_problems(_doc()) == []


def _other_uv(doc: dict, texts: list[str]) -> None:
    texts[1] = UV_VERSION.sub("uv==0.0.1 ", texts[1])


def _isolated_build(doc: dict, texts: list[str]) -> None:
    _step(doc, "build-python", "-m build")["run"] = "python -m build"


def _export_first(doc: dict, texts: list[str]) -> None:
    steps = doc["jobs"]["build-python"]["steps"]
    steps.insert(0, steps.pop(steps.index(_step(doc, "build-python", "uv export"))))


def _install_first(doc: dict, texts: list[str]) -> None:
    step = _step(doc, "publish-typescript", NPM_INSTALL)
    step["run"] = f"{NPM_INSTALL}\n" + step["run"].replace(NPM_INSTALL, "")


@pytest.mark.parametrize(
    "plant, named",
    [
        (_other_uv, "uv versions"),
        (_isolated_build, "builds"),
        (_export_first, "uv export"),
        (_install_first, "openssl"),
    ],
)
def test_negctl_a_release_with_one_step_wrong_is_refused(plant, named: str) -> None:
    # NEGCTL: each copy differs from the shipped release in one place
    doc, texts = _doc(), _uv_texts()
    plant(doc, texts)
    found = _release_problems(doc, texts)
    assert len(found) == 1 and named in found[0], found
