# Copyright 2026 Asqav
# SPDX-License-Identifier: Apache-2.0
"""Every release signs where its files came from and what they depend on."""

from __future__ import annotations

import copy
import json
import os
import re
import subprocess
from pathlib import Path

import pytest
import yaml

from tests.test_publish_environments import NPM_STAGE, PYPI_PUBLISH
from tests.test_publish_runner_isolation import WORKFLOWS

SBOM_PATHS = {
    "publish-python": "release/sbom.cdx.json",
    "publish-typescript": "${{ runner.temp }}/sbom.cdx.json",
}
SBOM_COMMAND = re.compile(r"^(?:uv export|npm sbom) ", re.MULTILINE)
PYTHON_FILES = "release/dist/*"
PYPI_UPLOAD = f"python {PYPI_PUBLISH}"
TARBALL = "${{ steps.pack.outputs.tarball }}"
BINARIES = "release-assets/asqav-verify-*"
PROVENANCE = "actions/attest-build-provenance"
SBOM = "actions/attest"
# workflow, job, action, what it signs, the step that ships those files
RELEASES = [
    ("publish.yml", "publish-python", SBOM, PYTHON_FILES, PYPI_UPLOAD),
    ("publish.yml", "publish-typescript", SBOM, TARBALL, NPM_STAGE),
    ("publish.yml", "publish-typescript", PROVENANCE, TARBALL, NPM_STAGE),
    ("build-verifier-binary.yml", "release", PROVENANCE, BINARIES, "softprops/action-gh-release"),
]
SBOM_COMMANDS = {
    "build-python": ("uv export ", "--frozen --no-dev", "--format cyclonedx1.5"),
    "publish-typescript": ("npm sbom ", "--omit dev", "--sbom-format cyclonedx"),
}


# What npm sbom prints: the root package carries the name of its folder
NPM_SBOM = {
    "bomFormat": "CycloneDX",
    "metadata": {"component": {"bom-ref": "@asqav/sdk@9.9.9", "name": "typescript"}},
    "components": [{"name": "@noble/post-quantum"}],
}


def _jobs(workflow: str) -> dict:
    return yaml.safe_load((WORKFLOWS / workflow).read_text(encoding="utf-8"))["jobs"]


def _at(steps: list[dict], marker: str) -> list[int]:
    return [
        i
        for i, step in enumerate(steps)
        if step.get("uses", "").split("@")[0] == marker or step.get("run", "").startswith(marker)
    ]


def _problems(job: dict, name: str, action: str, subject: str, ship: str) -> list[str]:
    steps = job["steps"]
    signs, ships = _at(steps, action), _at(steps, ship)
    if len(signs) != 1 or len(ships) != 1:
        return [f"{action} runs {len(signs)} times, {ship} {len(ships)} times"]
    out = []
    step = steps[signs[0]]
    expected = {"subject-path": subject}
    if action == SBOM:
        expected["sbom-path"] = SBOM_PATHS[name]
    if step.get("with") != expected:
        out.append(f"{action} signs {step.get('with')}")
    if "if" in step or "continue-on-error" in step:
        out.append(f"{action} can be left out")
    if signs[0] > ships[0]:
        out.append(f"{action} runs after the files are out")
    if {job["permissions"].get(name) for name in ("id-token", "attestations")} != {"write"}:
        out.append("the job can not sign")
    return out


@pytest.mark.parametrize("workflow, name, action, subject, ship", RELEASES)
def test_release_files_are_signed_before_they_ship(workflow, name, action, subject, ship) -> None:
    assert _problems(_jobs(workflow)[name], name, action, subject, ship) == []


def _sbom_step(name: str) -> tuple[int, str]:
    """The place and the script of the one step that writes the SBOM."""
    steps = _jobs("publish.yml")[name]["steps"]
    found = [(i, s["run"]) for i, s in enumerate(steps) if SBOM_COMMAND.search(s.get("run", ""))]
    assert len(found) == 1, f"{name} writes its SBOM in {len(found)} steps"
    return found[0]


@pytest.mark.parametrize("name", SBOM_COMMANDS)
def test_the_signed_sbom_lists_the_locked_runtime_dependencies(name: str) -> None:
    _, script = _sbom_step(name)
    for part in SBOM_COMMANDS[name]:
        assert part in script


def test_the_npm_sbom_is_written_before_it_is_signed() -> None:
    write, _ = _sbom_step("publish-typescript")
    assert write < _at(_jobs("publish.yml")["publish-typescript"]["steps"], SBOM)[0]


def _write_npm_sbom(folder: Path, package: dict, npm_exit: int = 0) -> tuple[int, str]:
    """Run the npm step of the workflow with a stand-in for npm."""
    _, script = _sbom_step("publish-typescript")
    (folder / "package.json").write_text(json.dumps(package), encoding="utf-8")
    (folder / "npm.json").write_text(json.dumps(NPM_SBOM), encoding="utf-8")
    npm = folder / "npm"
    npm.write_text(f"#!/bin/sh\ncat npm.json\nexit {npm_exit}\n", encoding="utf-8")
    npm.chmod(0o755)
    env = os.environ | {"PATH": f"{folder}:{os.environ['PATH']}", "RUNNER_TEMP": str(folder)}
    done = subprocess.run(["bash", "-e", "-c", script], cwd=folder, env=env, check=False)
    return done.returncode, (folder / "sbom.cdx.json").read_text(encoding="utf-8")


def test_the_npm_sbom_has_the_name_of_the_package(tmp_path: Path) -> None:
    package = json.loads((WORKFLOWS.parents[1] / "typescript/package.json").read_text())
    code, written = _write_npm_sbom(tmp_path, package)
    expected = copy.deepcopy(NPM_SBOM)
    expected["metadata"]["component"]["name"] = "@asqav/sdk"
    assert code == 0
    assert json.loads(written) == expected


@pytest.mark.parametrize("package", [{"version": "9.9.9"}, {"name": "", "version": "9.9.9"}])
def test_negctl_a_package_without_a_name_gets_no_sbom(tmp_path: Path, package: dict) -> None:
    code, written = _write_npm_sbom(tmp_path, package)
    assert code != 0
    assert written == ""


def test_negctl_a_failed_npm_stops_the_release(tmp_path: Path) -> None:
    code, _ = _write_npm_sbom(tmp_path, {"name": "@asqav/sdk"}, npm_exit=1)
    assert code == 1


@pytest.mark.parametrize("workflow, name, action, subject, ship", RELEASES)
def test_negctl_a_release_that_skips_the_signature_is_refused(
    workflow, name, action, subject, ship
) -> None:
    # NEGCTL: each copy differs from the shipped job in one place
    good = _jobs(workflow)[name]
    at = _at(good["steps"], action)
    assert len(at) == 1, f"{name} has no {action} step"
    gone, late, other, soft, mute = (copy.deepcopy(good) for _ in range(5))
    del gone["steps"][at[0]]
    late["steps"].append(late["steps"].pop(at[0]))
    other["steps"][at[0]]["with"]["subject-path"] = "README.md"
    soft["steps"][at[0]]["continue-on-error"] = True
    mute["permissions"]["attestations"] = "read"
    found = [_problems(job, name, action, subject, ship) for job in (gone, late, other, soft, mute)]
    assert [len(problems) for problems in found] == [1] * 5, found
