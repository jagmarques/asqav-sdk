"""Forks stay off our own runners, the publish job installs one npm."""

from __future__ import annotations

from collections.abc import Callable

import pytest
import yaml

from tests.test_publish_environments import PUBLISH_WORKFLOW
from tests.test_publish_runner_isolation import (
    PR_RUNNER,
    WORKFLOWS,
    _triggers,
    _workflow_files,
)

OWN_LABELS = """'["self-hosted","hz-ci-light"]'"""
PR_TRIGGERS = frozenset({"pull_request", "pull_request_target"})
PIN_STEP = {
    "name": "Install the hash-checked npm",
    "env": {
        "NPM_VERSION": "11.21.3",
        "NPM_SHA512": (
            "5Cf+jE+XctbhH/zjOOqXC+ity7eec/Tkk4Ql38tf6w+1htp2wYPHmE4c1R1Es3DY227Ac14+SLrl"
            "YJwkBicbTg=="
        ),
    },
    "run": (
        "set -euo pipefail\n"
        'npm pack "npm@$NPM_VERSION" --pack-destination "$RUNNER_TEMP"\n'
        'tarball="$RUNNER_TEMP/npm-$NPM_VERSION.tgz"\n'
        'test "$(openssl dgst -sha512 -binary "$tarball" | openssl base64 -A)" = '
        '"$NPM_SHA512"\n'
        'npm install -g "$tarball"\n'
    ),
}
PIN = PIN_STEP["run"]
PACK_STEP = {
    "name": "Pack the release tarball",
    "id": "pack",
    "working-directory": "typescript",
    "run": (
        "set -euo pipefail\n"
        'tarball="$RUNNER_TEMP/$(npm pack --silent --ignore-scripts '
        '--pack-destination "$RUNNER_TEMP")"\n'
        'echo "tarball=$tarball" >> "$GITHUB_OUTPUT"\n'
        'echo "sha256=$(openssl dgst -sha256 -r "$tarball" | cut -d \' \' -f 1)" >> '
        '"$GITHUB_OUTPUT"\n'
    ),
}
SBOM_STEP = {
    "name": "Write the SBOM of the locked runtime dependencies",
    "working-directory": "typescript",
    "run": (
        "set -euo pipefail\n"
        "npm sbom --omit dev --sbom-format cyclonedx | node -e '\n"
        '  const read = (from) => JSON.parse(require("fs").readFileSync(from, '
        '"utf8"));\n'
        "  const sbom = read(0);\n"
        '  const { name } = read("package.json");\n'
        '  if (!name) throw new Error("package.json has no name");\n'
        "  sbom.metadata.component.name = name;\n"
        "  console.log(JSON.stringify(sbom, null, 2));\n"
        '\' > "$RUNNER_TEMP/sbom.cdx.json"\n'
    ),
}
STAGE_STEP = {
    "name": "Stage the attested tarball",
    "env": {
        "TARBALL": "${{ steps.pack.outputs.tarball }}",
        "SHA256": "${{ steps.pack.outputs.sha256 }}",
        "NODE_AUTH_TOKEN": "${{ secrets.NPM_STAGE_TOKEN }}",
    },
    "run": 'tools/stage-npm-tarball.sh "$TARBALL" "$SHA256"',
}
#: They call npm further down the script, where the prefix check does not look
NPM_STEPS = (PACK_STEP, SBOM_STEP, STAGE_STEP)
#: Every run step a publish job may have, matched as a whole mapping
RUN_STEPS = (
    {
        "run": (
            "python -m pip install --require-hashes --no-deps --only-binary=:all: \\\n"
            "  -r tools/publish-build-requirements.txt\n"
        ),
    },
    {
        "run": "python -m build --no-isolation",
        "working-directory": "python",
    },
    {
        "name": "Write the SBOM of the locked runtime dependencies",
        "run": (
            "uv export --project ./python --frozen --no-dev --preview-features "
            "sbom-export \\\n"
            "  --format cyclonedx1.5 -o python/sbom.cdx.json\n"
        ),
    },
    {
        "name": "Name the digests of the release files",
        "id": "digests",
        "working-directory": "python",
        "run": (
            "set -euo pipefail\n"
            "sums=$(sha256sum dist/* sbom.cdx.json)\n"
            'printf \'sha256sums<<END\\n%s\\nEND\\n\' "$sums" >> "$GITHUB_OUTPUT"\n'
        ),
    },
    {
        "run": (
            "python -m pip install --require-hashes --no-deps --only-binary=:all: \\\n"
            "  -r tools/pypi-upload-requirements.txt\n"
        ),
    },
    {
        "run": "python tools/pypi_release.py check release",
    },
    {
        "run": "python tools/pypi_release.py upload release",
    },
    PIN_STEP,
    {
        "run": "npm ci",
        "working-directory": "typescript",
    },
    {
        "run": "npm run build",
        "working-directory": "typescript",
    },
    PACK_STEP,
    SBOM_STEP,
    STAGE_STEP,
)
SETUP_NODE = "actions/setup-node"
ACTIONS = frozenset(
    {
        "actions/checkout",
        "actions/setup-python",
        SETUP_NODE,
        "actions/upload-artifact",
        "actions/download-artifact",
        "actions/attest",
        "actions/attest-build-provenance",
    }
)
#: Other keys, env and defaults among them, can change what a step runs
#: YAML reads the "on" key as True
WORKFLOW_KEYS = frozenset({"name", True, "concurrency", "permissions", "jobs"})
JOB_KEYS = frozenset({"if", "runs-on", "timeout-minutes", "permissions", "environment", "steps"})
#: The two Python jobs pass the digests on, each key with only this value
JOB_EXTRAS = {
    "build-python": {
        "outputs": {"sha256sums": "${{ steps.digests.outputs.sha256sums }}"},
    },
    "publish-python": {
        "needs": "build-python",
        "env": {"SHA256SUMS": "${{ needs.build-python.outputs.sha256sums }}"},
    },
}


def _runner_problems(text: str) -> list[str]:
    doc = yaml.safe_load(text)
    if PR_TRIGGERS.isdisjoint(_triggers(doc)):
        return []
    return [
        f"{name} runs on {job.get('runs-on')!r}"
        for name, job in doc["jobs"].items()
        if job.get("runs-on") != PR_RUNNER
    ]


def _planted(trigger: str, runs_on: object) -> str:
    return yaml.safe_dump({"on": trigger, "jobs": {"a": {"runs-on": runs_on}}})


def test_a_fork_reaches_no_own_runner() -> None:
    found = {path.name: _runner_problems(path.read_text()) for path in _workflow_files(WORKFLOWS)}
    assert {name: problems for name, problems in found.items() if problems} == {}


@pytest.mark.parametrize("trigger", sorted(PR_TRIGGERS))
@pytest.mark.parametrize(
    "runs_on",
    [
        "hz-ci-light",
        ["self-hosted", "hz-ci-light"],
        "ubuntu-latest",
        [],
        "${{ matrix.os }}",
        {"group": PR_RUNNER},
        {"labels": PR_RUNNER},
        [PR_RUNNER],
        PR_RUNNER.replace("vars.CI_RUNS_ON_FORK", f"vars.CI_RUNS_ON_FORK || {OWN_LABELS}"),
        PR_RUNNER.replace("==", "!="),
        PR_RUNNER.replace("head.repo", "base.repo"),
    ],
    ids=[
        "own label", "own labels", "hosted label", "no label", "matrix", "group", "labels key",
        "list", "own runner as the fallback", "turned around", "base repository",
    ],
)
def test_NEGCTL_any_other_runner_is_refused_for_pull_requests(
    trigger: str, runs_on: object
) -> None:
    assert len(_runner_problems(_planted(trigger, runs_on))) == 1
    assert _runner_problems(_planted("push", runs_on)) == []
    assert _runner_problems(_planted(trigger, PR_RUNNER)) == []


def _action(step: dict) -> str:
    return step.get("uses", "").partition("@")[0]


def _is_permitted(step: dict) -> bool:
    return _action(step) in ACTIONS if "uses" in step else step in RUN_STEPS


def _runs_npm(step: dict) -> bool:
    if step == PIN_STEP:
        return False
    return step in NPM_STEPS or step.get("run", "").startswith("npm ")


def _pin_is_placed(steps: list[dict]) -> bool:
    """True for one pin after the last Node setup and before npm is used."""
    pins = [number for number, step in enumerate(steps) if step == PIN_STEP]
    setups = [number for number, step in enumerate(steps) if _action(step) == SETUP_NODE]
    first = next(number for number, step in enumerate(steps) if _runs_npm(step))
    return len(pins) == 1 and max(setups, default=-1) < pins[0] < first


def _job_problems(name: str, job: dict) -> list[str]:
    steps = job.get("steps", [])
    extras = JOB_EXTRAS.get(name, {})
    problems = [
        f"{name}: key {key}"
        for key, value in job.items()
        if key not in JOB_KEYS and (key not in extras or value != extras[key])
    ]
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
    """Checkout, Node setup, pin, npm ci, build, pack, SBOM, stage."""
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
        (
            lambda doc: _steps(doc)[2]["env"].update(NPM_VERSION="11.21.4"),
            [_refused(2), UNPINNED],
        ),
        (
            lambda doc: _steps(doc)[2]["env"].update(
                NPM_SHA512=PIN_STEP["env"]["NPM_SHA512"].swapcase()
            ),
            [_refused(2), UNPINNED],
        ),
    ],
    ids=[
        "setup-node after the pin", "pin behind a vertical tab", "workflow shell", "job shell",
        "dry run on the pin", "workflow dry run", "job dry run", "variable in a second job",
        "another npm version", "another npm digest",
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
        lambda steps: steps.insert(2, steps.pop(5)),
        lambda steps: steps.insert(2, steps.pop(7)),
        lambda steps: steps.insert(2, steps.pop(9)),
    ],
    ids=[
        "pin after publish", "same pin twice", "no pin",
        "pin after pack", "pin after sbom", "pin after stage",
    ],
)
def test_a_pin_that_is_not_once_before_npm_is_refused(
    change: Callable[[list[dict]], object]
) -> None:
    doc = _publish_doc()
    change(_steps(doc))
    assert _npm_problems(doc) == [UNPINNED]


@pytest.mark.parametrize("number", [2, 9], ids=["pin", "publish"])
@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("if", "false"),
        ("continue-on-error", True),
        ("shell", "cat {0}"),
        ("working-directory", "x"),
    ],
)
def test_a_step_that_may_not_run_is_refused(number: int, key: str, value: object) -> None:
    doc = _publish_doc()
    _steps(doc)[number][key] = value
    assert _refused(number) in _npm_problems(doc)


def test_a_pin_of_another_job_does_not_count() -> None:
    doc = _publish_doc()
    doc["jobs"]["other"] = {"steps": [_steps(doc)[9]]}
    assert _npm_problems(doc) == ["other: npm runs without the one pin after Node setup"]


def test_an_unlisted_action_is_refused() -> None:
    doc = _publish_doc()
    _steps(doc).insert(3, {"uses": "JS-DevTools/npm-publish@v3"})
    assert _npm_problems(doc) == [_refused(3)]


def test_a_workflow_without_an_npm_job_is_refused() -> None:
    doc = _publish_doc()
    del doc["jobs"][NPM_JOB]
    assert _npm_problems(doc) == ["no job runs npm"]
