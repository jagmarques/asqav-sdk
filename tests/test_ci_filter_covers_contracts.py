"""ci.yml path filters name the repository paths their jobs read."""

from __future__ import annotations

from pathlib import Path

import yaml

CI = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "ci.yml"
REQUIRED = {
    "python": (
        ".github/workflows/**",
        "LICENSE",
        "README.md",
        "conformance/**",
        "contracts/**",
        "docs/**",
        "examples/**",
        "python/**",
        "tests/test_ci_filter_covers_contracts.py",
        "tools/**",
        "tools/stage-npm-tarball.sh",
        "typescript/**",
        "verifier/**",
        "verifier/artifact_probe/**",
    ),
    "typescript": (
        ".github/workflows/ci.yml",
        "LICENSE",
        "conformance/**",
        "contracts/**",
        "python/src/asqav/cli.py",
        "python/src/asqav/sdk_constants.json",
        "python/tests/fixtures/**",
        "typescript/**",
        "verifier/**",
    ),
    "verifier": ("contracts/**",),
}


def _filters() -> dict[str, list[str]]:
    steps = yaml.safe_load(CI.read_text(encoding="utf-8"))["jobs"]["changes"]["steps"]
    step = next(s for s in steps if s.get("id") == "filter")
    return yaml.safe_load(step["with"]["filters"])


def _missing(filters: dict[str, list[str]]) -> list[str]:
    return [
        f"{area}: {path}"
        for area, paths in REQUIRED.items()
        for path in paths
        if path not in filters.get(area, [])
    ]


def test_every_filter_names_the_inputs_of_its_job() -> None:
    assert _missing(_filters()) == []


def test_negctl_a_filter_without_contracts_is_reported() -> None:
    planted = _filters()
    planted["verifier"] = [p for p in planted["verifier"] if p != "contracts/**"]
    assert _missing(planted) == ["verifier: contracts/**"]


def test_negctl_a_filter_without_a_read_folder_is_reported() -> None:
    for area, path in (("python", "docs/**"), ("typescript", "python/tests/fixtures/**")):
        planted = _filters()
        planted[area] = [p for p in planted[area] if p != path]
        assert _missing(planted) == [f"{area}: {path}"]


def test_ci_runs_this_file() -> None:
    jobs = yaml.safe_load(CI.read_text(encoding="utf-8"))["jobs"].values()
    runs = [step.get("run", "") for job in jobs for step in job["steps"]]
    assert any(f"tests/{Path(__file__).name}" in run for run in runs)
