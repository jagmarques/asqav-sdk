"""Pull request jobs run on hosted runners, the publish job installs one npm."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from tests.test_publish_environments import PUBLISH_WORKFLOW
from tests.test_publish_runner_isolation import WORKFLOWS, _triggers, _workflow_files

HOSTED_LABELS = frozenset({"ubuntu-latest"})
PR_TRIGGERS = frozenset({"pull_request", "pull_request_target"})
NAMES_NPM = re.compile("np[mx]")
PINNED_NPM = re.compile("npm install -g npm@[0-9]+[.][0-9]+[.][0-9]+")
NPM_LINES = frozenset({"npm ci", "npm run build", "npm publish --access public"})
RUN_STEP_KEYS = frozenset({"name", "run", "working-directory", "env"})
PIN = "npm install -g npm@11.5.1"
PUBLISH = "npm publish --access public"


def _is_hosted(runs_on: object) -> bool:
    """True for hosted labels only; a runner group may bear any name."""
    labels = [runs_on] if isinstance(runs_on, str) else runs_on
    if not isinstance(labels, list) or not labels:
        return False
    return all(isinstance(label, str) and label in HOSTED_LABELS for label in labels)


def _runner_problems(text: str) -> list[str]:
    doc = yaml.safe_load(text)
    if PR_TRIGGERS.isdisjoint(_triggers(doc)):
        return []
    return [
        f"{name} runs on {job.get('runs-on')!r}"
        for name, job in doc["jobs"].items()
        if not _is_hosted(job.get("runs-on"))
    ]


def test_pull_request_jobs_run_only_on_hosted_runners() -> None:
    found = {path.name: _runner_problems(path.read_text()) for path in _workflow_files(WORKFLOWS)}
    assert {name: problems for name, problems in found.items() if problems} == {}


@pytest.mark.parametrize(
    "runs_on",
    [
        "hz-ci-light",
        "[self-hosted, hz-ci-light]",
        "[ubuntu-latest, hz-ci-light]",
        "[]",
        "${{ matrix.os }}",
        "{group: ubuntu-latest}",
        "{labels: ubuntu-latest}",
        "{group: ubuntu-latest, labels: ubuntu-latest}",
    ],
)
@pytest.mark.parametrize("trigger", sorted(PR_TRIGGERS))
def test_any_other_runner_is_refused_for_pull_requests(trigger: str, runs_on: str) -> None:
    job = f"jobs:\n  a:\n    runs-on: {runs_on}\n"
    assert len(_runner_problems(f"on: {trigger}\n{job}")) == 1
    assert _runner_problems(f"on: push\n{job}") == []


@pytest.mark.parametrize("runs_on", ["ubuntu-latest", "[ubuntu-latest]"])
def test_a_hosted_label_is_accepted(runs_on: str) -> None:
    assert _runner_problems(f"on: pull_request\njobs:\n  a:\n    runs-on: {runs_on}\n") == []


def _npm_job_problems(job: dict) -> list[str]:
    """Whole lines are compared, so no shell syntax has to be understood."""
    steps = [step for step in job["steps"] if "run" in step]
    lines = [line.strip() for step in steps for line in step["run"].splitlines()]
    lines = [line for line in lines if line and not line.startswith("#")]
    pins = [line for line in lines if PINNED_NPM.fullmatch(line)]
    problems = [line for line in lines if line not in pins and line not in NPM_LINES]
    problems += [key for step in steps for key in step if key not in RUN_STEP_KEYS]
    if len(pins) != 1 or lines[0] != pins[0]:
        problems.append("the first line is not the only exact npm install")
    return problems


def _npm_problems(text: str) -> list[str]:
    """What is wrong in the jobs of a publish workflow that name npm or npx."""
    jobs = [job for job in yaml.safe_load(text)["jobs"].values() if _names_npm(job)]
    if not jobs:
        return ["no job names npm"]
    return [problem for job in jobs for problem in _npm_job_problems(job)]


def _names_npm(job: dict) -> bool:
    return NAMES_NPM.search(yaml.safe_dump(job)) is not None


def _publish_workflow(*scripts: str, **step: object) -> str:
    """One job for each script, its run step carries the given extra keys."""
    jobs = {
        f"publish-{number}": {"steps": [{"uses": "a/b@c"}, {"run": script, **step}]}
        for number, script in enumerate(scripts)
    }
    return yaml.safe_dump({"jobs": jobs})


def test_the_publish_workflow_installs_one_exact_npm() -> None:
    assert _npm_problems(PUBLISH_WORKFLOW.read_text()) == []


def test_a_pin_before_the_known_lines_is_accepted() -> None:
    script = f"# installs the publisher\n{PIN}\n\nnpm ci\nnpm run build\n{PUBLISH}\n"
    assert _npm_problems(_publish_workflow(script, name="publish")) == []
    assert _npm_problems(_publish_workflow(script, "python -m build")) == []


@pytest.mark.parametrize(
    "loose",
    [
        "npm install -g npm",
        "npm install -g npm@latest",
        "npm install -g npm@^11.5.1",
        "npm install -g npm@~11.2",
        "npm i --location=global npm@11",
        "sudo npm install -g npm@latest",
        "npx npm@latest publish",
    ],
)
def test_a_loose_npm_is_refused_beside_a_pinned_one(loose: str) -> None:
    for line in (loose, f"{PIN} && {loose}", f"echo build#1 && {loose}", f"npm ci  # {loose}"):
        assert _npm_problems(_publish_workflow(f"{PIN}\n{line}")) == [line]
    assert _npm_problems(_publish_workflow(f"# {PIN}\n{loose}")) == [
        loose,
        "the first line is not the only exact npm install",
    ]


@pytest.mark.parametrize(
    "script",
    [
        f"printf '%s' ';' '{PIN}'",
        f"printf '%s' '|' '{PIN}'",
        f"printf '%s' '&' '{PIN}'",
        f"cat <<END\n{PIN}\nEND",
        f"if false; then\n{PIN}\nfi",
        f"{PUBLISH}\n{PIN}",
        f"{PIN}\nnpm install -g npm@11.5.2",
        f"{PIN}\n{PIN}",
        PUBLISH,
    ],
    ids=[
        "quoted semicolon", "quoted pipe", "quoted ampersand", "here document", "dead branch",
        "pin after publish", "two versions", "same pin twice", "no pin",
    ],
)
def test_a_pin_that_does_not_run_first_and_alone_is_refused(script: str) -> None:
    missing = "the first line is not the only exact npm install"
    assert missing in _npm_problems(_publish_workflow(script))


def test_a_pin_of_another_job_or_of_a_skipped_step_does_not_count() -> None:
    assert _npm_problems(_publish_workflow(f"{PIN}\nnpm ci", PUBLISH)) != []
    for key, value in {"if": "false", "continue-on-error": True, "shell": "cat {0}"}.items():
        assert _npm_problems(_publish_workflow(f"{PIN}\n{PUBLISH}", **{key: value})) == [key]


def test_a_workflow_without_an_npm_job_is_refused() -> None:
    assert _npm_problems(_publish_workflow("python -m build")) == ["no job names npm"]
