# Copyright 2026 Asqav
# SPDX-License-Identifier: Apache-2.0
"""Every release signs where its files came from and what they depend on."""

from __future__ import annotations

import copy

import pytest
import yaml

from tests.test_publish_runner_isolation import WORKFLOWS

SBOM_PATH = "${{ runner.temp }}/sbom.cdx.json"
SBOM_FILE = '"$RUNNER_TEMP/sbom.cdx.json"'
PYTHON_FILES = "python/dist/*"
TARBALL = "${{ steps.pack.outputs.tarball }}"
BINARIES = "release-assets/asqav-verify-*"
PROVENANCE = "actions/attest-build-provenance"
SBOM = "actions/attest"
# workflow, job, action, what it signs, the step that ships those files
RELEASES = [
    ("publish.yml", "publish-python", SBOM, PYTHON_FILES, "pypa/gh-action-pypi-publish"),
    ("publish.yml", "publish-typescript", SBOM, TARBALL, "tools/stage-npm-tarball.sh"),
    ("publish.yml", "publish-typescript", PROVENANCE, TARBALL, "tools/stage-npm-tarball.sh"),
    ("build-verifier-binary.yml", "release", PROVENANCE, BINARIES, "softprops/action-gh-release"),
]
SBOM_COMMANDS = {
    "publish-python": ("uv export ", "--frozen --no-dev", "--format cyclonedx1.5"),
    "publish-typescript": ("npm sbom ", "--omit dev", "--sbom-format cyclonedx"),
}


def _jobs(workflow: str) -> dict:
    return yaml.safe_load((WORKFLOWS / workflow).read_text(encoding="utf-8"))["jobs"]


def _at(steps: list[dict], marker: str) -> list[int]:
    return [
        i
        for i, step in enumerate(steps)
        if step.get("uses", "").split("@")[0] == marker or step.get("run", "").startswith(marker)
    ]


def _problems(job: dict, action: str, subject: str, ship: str) -> list[str]:
    steps = job["steps"]
    signs, ships = _at(steps, action), _at(steps, ship)
    if len(signs) != 1 or len(ships) != 1:
        return [f"{action} runs {len(signs)} times, {ship} {len(ships)} times"]
    out = []
    step = steps[signs[0]]
    expected = {"subject-path": subject} | ({"sbom-path": SBOM_PATH} if action == SBOM else {})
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
    assert _problems(_jobs(workflow)[name], action, subject, ship) == []


@pytest.mark.parametrize("name", SBOM_COMMANDS)
def test_the_signed_sbom_lists_the_locked_runtime_dependencies(name: str) -> None:
    steps = _jobs("publish.yml")[name]["steps"]
    (write,) = [i for i, step in enumerate(steps) if SBOM_FILE in step.get("run", "")]
    assert write < _at(steps, SBOM)[0]
    for part in SBOM_COMMANDS[name]:
        assert part in steps[write]["run"]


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
    found = [_problems(job, action, subject, ship) for job in (gone, late, other, soft, mute)]
    assert [len(problems) for problems in found] == [1] * 5, found
