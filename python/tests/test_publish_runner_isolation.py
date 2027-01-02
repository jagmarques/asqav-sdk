"""Only tag-pushed or manual workflows may use the hz-publish runner."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[2] / ".github" / "workflows"
PUBLISH_LABEL = "hz-publish"
SUFFIXES = (".yml", ".yaml")
#: The own light runner, or for a fork the pool that a repository variable names
PR_RUNNER = (
    "${{ fromJSON((!github.event.pull_request"
    " || github.event.pull_request.head.repo.full_name == github.repository)"
    """ && '["self-hosted","hz-ci-light"]' || vars.CI_RUNS_ON_FORK) }}"""
)
#: Every job that may write, all others keep the read-only default
WRITE_GRANTS = {
    ("build-verifier-binary.yml", "release"): {"contents", "id-token", "attestations"},
    ("publish.yml", "publish-python"): {"id-token", "attestations"},
    ("publish.yml", "publish-typescript"): {"id-token", "attestations"},
}


def _strings(node: object) -> list[str]:
    if isinstance(node, str):
        return [node]
    if isinstance(node, list):
        return [s for item in node for s in _strings(item)]
    if isinstance(node, dict):
        return [s for item in node.values() for s in _strings(item)]
    return []


def _uses_publish_runner(doc: dict) -> bool:
    jobs = doc.get("jobs") or {}
    for job in jobs.values():
        labels = _strings(job.get("runs-on"))
        if any(PUBLISH_LABEL in s or ("${{" in s and s != PR_RUNNER) for s in labels):
            return True
    return False


def _triggers(doc: dict) -> dict:
    on = doc.get("on", doc.get(True))
    if isinstance(on, str):
        return {on: None}
    if isinstance(on, list):
        return {name: None for name in on}
    return on or {}


def _tag_only_push(push: object) -> bool:
    if not isinstance(push, dict) or not push.get("tags"):
        return False
    return set(push) == {"tags"}


def _problems(name: str, text: str) -> list[str]:
    doc = yaml.safe_load(text) or {}
    if not _uses_publish_runner(doc):
        return []
    out = []
    for trigger, body in _triggers(doc).items():
        if trigger == "workflow_dispatch":
            continue
        if trigger == "push" and _tag_only_push(body):
            continue
        out.append(f"{name}: {trigger} can reach the {PUBLISH_LABEL} runner")
    return out


def _workflow_files(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if p.suffix in SUFFIXES)


def _all_problems(root: Path) -> dict[str, list[str]]:
    found = {}
    for f in _workflow_files(root):
        found[f.name] = _problems(f.name, f.read_text())
    return found


def test_publish_runner_is_reached_only_by_tag_or_manual_runs() -> None:
    used = [
        f
        for f in _workflow_files(WORKFLOWS)
        if _uses_publish_runner(yaml.safe_load(f.read_text()))
    ]
    assert used, f"no workflow uses {PUBLISH_LABEL}"
    assert {n: p for n, p in _all_problems(WORKFLOWS).items() if p} == {}


def test_a_workflow_on_the_publish_runner_with_another_trigger_is_refused() -> None:
    # NEGCTL: planted workflows run through the same _problems as the real ones
    forms = {
        "inline": f"runs-on: [self-hosted, {PUBLISH_LABEL}]",
        "block": f"runs-on:\n      - self-hosted\n      - {PUBLISH_LABEL}",
        "labels": f"runs-on:\n      labels: [{PUBLISH_LABEL}]",
        "string": f"runs-on: {PUBLISH_LABEL}",
    }
    triggers = [
        "pull_request",
        "pull_request_target",
        "pull_request_review",
        "pull_request_review_comment",
        "issue_comment",
        "issues",
        "schedule",
        "workflow_run",
        "workflow_call",
        "repository_dispatch",
        "check_run",
        "create",
    ]
    for form, runs_on in forms.items():
        job = f"jobs:\n  j:\n    {runs_on}\n"
        for t in triggers:
            text = f"on:\n  {t}:\n  workflow_dispatch:\n{job}"
            assert _problems("planted.yml", text), (form, t)
        for push in (
            "push:",
            "push:\n    branches: [main]",
            "push:\n    branches-ignore: [x]",
            "push:\n    paths: ['a']",
            "push:\n    tags: []",
            "push:\n    tags: ['v*']\n    branches: [main]",
        ):
            text = f"on:\n  {push}\n{job}"
            assert _problems("planted.yml", text), (form, push)
    job = f"jobs:\n  j:\n    runs-on: [{PUBLISH_LABEL}]\n"
    assert _problems("planted.yml", f"on: pull_request\n{job}")
    assert _problems("planted.yml", f"on: [push, workflow_dispatch]\n{job}")
    expr = "jobs:\n  j:\n    runs-on: ${{ matrix.os }}\n"
    assert _problems("planted.yml", f"on:\n  pull_request:\n{expr}")
    exact = {"on": "pull_request", "jobs": {"j": {"runs-on": PR_RUNNER}}}
    near = {"on": "pull_request", "jobs": {"j": {"runs-on": f"{PR_RUNNER} "}}}
    assert _problems("planted.yml", yaml.safe_dump(near))
    assert _problems("planted.yml", yaml.safe_dump(exact)) == []


def test_allowed_triggers_and_other_runners_pass() -> None:
    job = f"jobs:\n  j:\n    runs-on: [self-hosted, {PUBLISH_LABEL}]\n"
    clean = f"on:\n  push:\n    tags: ['v*']\n  workflow_dispatch:\n{job}"
    assert _problems("planted.yml", clean) == []
    other = "on:\n  pull_request:\njobs:\n  j:\n    runs-on: [self-hosted]\n"
    assert _problems("planted.yml", other) == []


def test_yaml_extension_workflows_are_checked(tmp_path: Path) -> None:
    # NEGCTL: planted b.yaml on the publish runner with a PR trigger
    job = f"jobs:\n  j:\n    runs-on: [self-hosted, {PUBLISH_LABEL}]\n"
    (tmp_path / "a.yml").write_text(f"on:\n  workflow_dispatch:\n{job}")
    (tmp_path / "b.yaml").write_text(f"on:\n  pull_request:\n{job}")
    (tmp_path / "c.txt").write_text(f"on:\n  pull_request:\n{job}")
    found = _all_problems(tmp_path)
    assert sorted(found) == ["a.yml", "b.yaml"]
    assert found["a.yml"] == []
    assert found["b.yaml"]


def _job_problems(job: dict) -> list[str]:
    problems = []
    timeout = job.get("timeout-minutes")
    if type(timeout) is not int or timeout <= 0:
        problems.append("missing or invalid timeout")
    for step in [job, *job.get("steps", [])]:
        if "uses" in step and not re.fullmatch(r"[^@]+@[0-9a-f]{40}", step["uses"]):
            problems.append(f"mutable action: {step['uses']}")
    return problems


def _workflow_problems(doc: dict) -> list[str]:
    problems = [error for job in doc["jobs"].values() for error in _job_problems(job)]
    policy = doc.get("concurrency") or {}
    group = policy.get("group", "")
    if "github.workflow" not in group or "github.ref" not in group:
        problems.append("missing workflow or ref grouping")
    if policy.get("cancel-in-progress") != "${{ github.event_name == 'pull_request' }}":
        problems.append("unsafe cancellation")
    triggers = _triggers(doc)
    if "push" in triggers and not _tag_only_push(triggers["push"]):
        if "github.event_name == 'pull_request' && github.ref || github.run_id" not in group:
            problems.append("push runs share a pending slot")
    return problems


def test_NEGCTL_workflow_pins_timeouts_and_concurrency() -> None:
    docs = {p.name: yaml.safe_load(p.read_text()) for p in _workflow_files(WORKFLOWS)}
    ci = docs["ci.yml"]
    planted = {"steps": [{"uses": "actions/checkout@v4"}]}
    assert _job_problems(planted) == [
        "missing or invalid timeout",
        "mutable action: actions/checkout@v4",
    ]
    shared = dict(ci.get("concurrency", {}), group="${{ github.workflow }}-${{ github.ref }}")
    assert "push runs share a pending slot" in _workflow_problems(dict(ci, concurrency=shared))
    assert "missing workflow or ref grouping" in _workflow_problems(dict(ci, concurrency={}))
    failures = {name: errors for name, doc in docs.items() if (errors := _workflow_problems(doc))}
    assert failures == {}
    steps = ci["jobs"]["changes"]["steps"]
    filters = next(step["with"]["filters"] for step in steps if step.get("id") == "filter")
    assert ".github/workflows/**" in yaml.safe_load(filters)["python"]


def _default_problems(doc: dict) -> list[str]:
    granted = doc.get("permissions")
    if not isinstance(granted, dict) or granted.get("contents") != "read":
        return ["the default is not contents: read"]
    return [f"the default grants {scope}" for scope, level in granted.items() if level != "read"]


def _write_scopes(job: dict) -> set[str]:
    granted = job.get("permissions") or {}
    if isinstance(granted, str):
        return set() if granted == "read-all" else {granted}
    return {scope for scope, level in granted.items() if level == "write"}


def test_every_workflow_reads_by_default_and_only_known_jobs_write() -> None:
    docs = {path.name: yaml.safe_load(path.read_text()) for path in _workflow_files(WORKFLOWS)}
    assert {name: found for name, doc in docs.items() if (found := _default_problems(doc))} == {}
    assert {
        (name, job_id): scopes
        for name, doc in docs.items()
        for job_id, job in doc["jobs"].items()
        if (scopes := _write_scopes(job))
    } == WRITE_GRANTS


@pytest.mark.parametrize(
    "default",
    [
        "",
        "permissions:",
        "permissions: {}",
        "permissions: write-all",
        "permissions: {contents: write}",
        "permissions: {packages: read}",
        "permissions: {contents: read, packages: write}",
    ],
)
def test_NEGCTL_a_missing_or_writing_default_is_refused(default: str) -> None:
    jobs = "jobs:\n  a:\n    runs-on: ubuntu-latest\n"
    assert _default_problems(yaml.safe_load(f"{default}\n{jobs}")) != []
    assert _default_problems(yaml.safe_load(f"permissions: {{contents: read}}\n{jobs}")) == []


@pytest.mark.parametrize("granted", ["write-all", {"contents": "read", "packages": "write"}])
def test_NEGCTL_a_write_grant_of_a_job_is_seen(granted: object) -> None:
    assert len(_write_scopes({"permissions": granted})) == 1
    assert _write_scopes({"permissions": {"contents": "read"}}) == set()


def test_NEGCTL_contents_write_on_the_python_upload_job_is_refused() -> None:
    doc = yaml.safe_load((WORKFLOWS / "publish.yml").read_text())
    job = doc["jobs"]["publish-python"]
    job["permissions"]["contents"] = "write"
    assert _write_scopes(job) != WRITE_GRANTS[("publish.yml", "publish-python")]
