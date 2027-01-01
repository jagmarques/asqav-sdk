"""Pull request jobs run on hosted runners, the publish job installs one npm."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from tests.test_publish_environments import PUBLISH_WORKFLOW
from tests.test_publish_runner_isolation import WORKFLOWS, _triggers, _workflow_files

HOSTED_LABELS = frozenset({"ubuntu-latest"})
PR_TRIGGERS = frozenset({"pull_request", "pull_request_target"})
PIN = "npm install -g npm@11.5.1"
PIN_STEP = {"run": PIN}
TS = "typescript"
#: Every run step a publish job may have, matched as a whole mapping
RUN_STEPS = (
    {"run": "pip install build"},
    {"run": "python -m build", "working-directory": "python"},
    PIN_STEP,
    {"run": "npm ci", "working-directory": TS},
    {"run": "npm run build", "working-directory": TS},
    {
        "run": "npm publish --access public",
        "working-directory": TS,
        "env": {"NODE_AUTH_TOKEN": "${{ secrets.NPM_TOKEN }}"},
    },
)
SETUP_NODE = "actions/setup-node"
ACTIONS = frozenset(
    {"actions/checkout", "actions/setup-python", SETUP_NODE, "pypa/gh-action-pypi-publish"}
)
#: Other keys, env and defaults among them, can change what a step runs
#: YAML reads the "on" key as True
WORKFLOW_KEYS = frozenset({"name", True, "concurrency", "permissions", "jobs"})
JOB_KEYS = frozenset({"if", "runs-on", "timeout-minutes", "permissions", "environment", "steps"})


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


def _action(step: dict) -> str:
    return step.get("uses", "").partition("@")[0]


def _is_permitted(step: dict) -> bool:
    return _action(step) in ACTIONS if "uses" in step else step in RUN_STEPS


def _runs_npm(step: dict) -> bool:
    return step != PIN_STEP and step.get("run", "").startswith("npm ")


def _pin_is_placed(steps: list[dict]) -> bool:
    """True for one pin after the last Node setup and before npm is used."""
    pins = [number for number, step in enumerate(steps) if step == PIN_STEP]
    setups = [number for number, step in enumerate(steps) if _action(step) == SETUP_NODE]
    first = next(number for number, step in enumerate(steps) if _runs_npm(step))
    return len(pins) == 1 and max(setups, default=-1) < pins[0] < first


def _job_problems(name: str, job: dict) -> list[str]:
    steps = job.get("steps", [])
    problems = [f"{name}: key {key}" for key in job if key not in JOB_KEYS]
    problems += [
        f"{name}: step {number} is not permitted"
        for number, step in enumerate(steps)
        if not _is_permitted(step)
    ]
    if any(map(_runs_npm, steps)) and not _pin_is_placed(steps):
        problems.append(f"{name}: npm runs without the one pin after Node setup")
    return problems


def _npm_problems(doc: dict) -> list[str]:
    """What a publish workflow holds beyond the permitted keys and steps."""
    problems = [f"workflow: key {key}" for key in doc if key not in WORKFLOW_KEYS]
    for name, job in doc["jobs"].items():
        problems += _job_problems(name, job)
    if not any(_runs_npm(step) for job in doc["jobs"].values() for step in job.get("steps", [])):
        problems.append("no job runs npm")
    return problems


NPM_JOB = "publish-typescript"
UNPINNED = f"{NPM_JOB}: npm runs without the one pin after Node setup"
DRY_RUN = {"NPM_CONFIG_DRY_RUN": "true"}
SHELL = {"run": {"shell": "cat {0}"}}


def _refused(number: int) -> str:
    return f"{NPM_JOB}: step {number} is not permitted"


def _publish_doc() -> dict:
    """The real publish workflow, a fresh copy for each planted change."""
    return yaml.safe_load(PUBLISH_WORKFLOW.read_text())


def _steps(doc: dict) -> list[dict]:
    """Checkout, Node setup, pin, npm ci, build and publish, in that order."""
    return doc["jobs"][NPM_JOB]["steps"]


def test_the_publish_workflow_installs_one_exact_npm() -> None:
    assert _npm_problems(_publish_doc()) == []


def _second_job_runs_a_variable(doc: dict) -> None:
    doc["env"] = {"CLI": "npm"}
    doc["jobs"]["other"] = {"steps": [{"run": "$CLI publish"}]}


@pytest.mark.parametrize(
    ("plant", "problems"),
    [
        (lambda doc: _steps(doc).insert(3, _steps(doc)[1]), [UNPINNED]),
        (lambda doc: _steps(doc)[2].update(run=f"# note\v{PIN}"), [_refused(2), UNPINNED]),
        (lambda doc: doc.update(defaults=SHELL), ["workflow: key defaults"]),
        (lambda doc: doc["jobs"][NPM_JOB].update(defaults=SHELL), [f"{NPM_JOB}: key defaults"]),
        (lambda doc: _steps(doc)[2].update(env=DRY_RUN), [_refused(2), UNPINNED]),
        (lambda doc: doc.update(env=DRY_RUN), ["workflow: key env"]),
        (lambda doc: doc["jobs"][NPM_JOB].update(env=DRY_RUN), [f"{NPM_JOB}: key env"]),
        (_second_job_runs_a_variable, ["workflow: key env", "other: step 0 is not permitted"]),
    ],
    ids=[
        "setup-node after the pin", "pin behind a vertical tab", "workflow shell", "job shell",
        "dry run on the pin", "workflow dry run", "job dry run", "variable in a second job",
    ],
)
def test_NEGCTL_a_change_that_swaps_or_silences_npm_is_refused(
    plant: Callable[[dict], object], problems: list[str]
) -> None:
    doc = _publish_doc()
    plant(doc)
    assert _npm_problems(doc) == problems


@pytest.mark.parametrize(
    "loose",
    [
        "npm install -g npm",
        "npm install -g npm@latest",
        "npm install -g npm@^11.5.1",
        "npm install -g npm@~11.2",
        "npm install -g npm@11.5.2",
        "npm i --location=global npm@11",
        "sudo npm install -g npm@latest",
        "npx npm@latest publish",
    ],
)
def test_a_loose_npm_is_refused_beside_the_pinned_one(loose: str) -> None:
    doc = _publish_doc()
    _steps(doc).insert(3, {"run": loose})
    assert _npm_problems(doc) == [_refused(3)]


@pytest.mark.parametrize(
    "script",
    [
        f"{PIN} && npm install -g npm@latest",
        f"echo build#1 && {PIN}",
        f"# {PIN}\nnpm install -g npm",
        f"printf '%s' ';' '{PIN}'",
        f"printf '%s' '|' '{PIN}'",
        f"printf '%s' '&' '{PIN}'",
        f"cat <<END\n{PIN}\nEND",
        f"if false; then\n{PIN}\nfi",
    ],
    ids=[
        "chained", "after a hash", "commented out", "quoted semicolon", "quoted pipe",
        "quoted ampersand", "here document", "dead branch",
    ],
)
def test_a_pin_step_with_any_other_script_is_refused(script: str) -> None:
    doc = _publish_doc()
    _steps(doc)[2]["run"] = script
    assert _npm_problems(doc) == [_refused(2), UNPINNED]


@pytest.mark.parametrize(
    "change",
    [
        lambda steps: steps.append(steps.pop(2)),
        lambda steps: steps.insert(2, steps[2]),
        lambda steps: steps.pop(2),
    ],
    ids=["pin after publish", "same pin twice", "no pin"],
)
def test_a_pin_that_is_not_once_before_npm_is_refused(
    change: Callable[[list[dict]], object]
) -> None:
    doc = _publish_doc()
    change(_steps(doc))
    assert _npm_problems(doc) == [UNPINNED]


@pytest.mark.parametrize("number", [2, 5], ids=["pin", "publish"])
@pytest.mark.parametrize(
    ("key", "value"),
    [("if", "false"), ("continue-on-error", True), ("shell", "cat {0}"), ("working-directory", "x")],
)
def test_a_step_that_may_not_run_is_refused(number: int, key: str, value: object) -> None:
    doc = _publish_doc()
    _steps(doc)[number][key] = value
    assert _refused(number) in _npm_problems(doc)


def test_a_pin_of_another_job_does_not_count() -> None:
    doc = _publish_doc()
    doc["jobs"]["other"] = {"steps": [_steps(doc)[5]]}
    assert _npm_problems(doc) == ["other: npm runs without the one pin after Node setup"]


def test_an_unlisted_action_is_refused() -> None:
    doc = _publish_doc()
    _steps(doc).insert(3, {"uses": "JS-DevTools/npm-publish@v3"})
    assert _npm_problems(doc) == [_refused(3)]


def test_a_workflow_without_an_npm_job_is_refused() -> None:
    doc = _publish_doc()
    del doc["jobs"][NPM_JOB]
    assert _npm_problems(doc) == ["no job runs npm"]
