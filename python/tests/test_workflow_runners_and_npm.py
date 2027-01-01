"""Pull request jobs run on hosted runners, the publish job installs one npm."""

from __future__ import annotations

import re
import shlex
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml

from tests.test_publish_runner_isolation import WORKFLOWS, _triggers, _workflow_files

HOSTED_LABELS = frozenset({"ubuntu-latest"})
PR_TRIGGERS = frozenset({"pull_request", "pull_request_target"})
NPM_COMMANDS = frozenset({"npm ci", "npm run build", "npm publish --access public"})
PINNED_NPM = re.compile(r"npm install -g npm@\d+\.\d+\.\d+")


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


def _commands(script: str) -> Iterator[str]:
    """The commands of a run step, without comments and quotes."""
    for line in script.replace("\\\n", " ").splitlines():
        lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
        lexer.whitespace_split = True
        words: list[str] = []
        for word in [*lexer, ";"]:
            if not set(word) <= set("();<>|&"):
                words.append(word)
            elif words:
                yield " ".join(words)
                words = []


def _npm_problems(text: str) -> list[str]:
    """Each npm or npx call of a publish workflow that is not a known one."""
    steps = [step for job in yaml.safe_load(text)["jobs"].values() for step in job["steps"]]
    calls = [
        command
        for step in steps
        for command in _commands(step.get("run", ""))
        if re.search(r"\bnp[mx]\b", command)
    ]
    pinned = [command for command in calls if PINNED_NPM.fullmatch(command)]
    problems = [] if pinned else ["no exact npm version is installed"]
    return problems + [c for c in calls if c not in NPM_COMMANDS and c not in pinned]


def _publish_workflow(script: str) -> str:
    return yaml.safe_dump({"jobs": {"publish": {"steps": [{"uses": "a/b@c"}, {"run": script}]}}})


def test_the_publish_workflow_installs_one_exact_npm() -> None:
    assert _npm_problems((WORKFLOWS / "publish.yml").read_text()) == []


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
    pinned = "npm install -g npm@11.5.1"
    assert _npm_problems(_publish_workflow(f"{pinned} && {loose}")) == [loose]
    assert _npm_problems(_publish_workflow(f"# {pinned}\n{loose}")) == [
        "no exact npm version is installed",
        loose,
    ]
    assert _npm_problems(_publish_workflow(f"{pinned}\nnpm ci  # {loose}")) == []
