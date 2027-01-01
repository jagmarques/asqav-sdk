"""Verify uv.lock extras and verifier workflow supply-chain controls."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "build-verifier-binary.yml"
BUILD_REQS = ROOT / "tools" / "verifier-build-requirements.txt"
PUBLISH_REQS = ROOT / "tools" / "publish-build-requirements.txt"
RELEASE_RUNNER = ["self-hosted", "hz-publish"]
TAG_ONLY = "startsWith(github.ref, 'refs/tags/verifier-binary-')"
ANY_TAG = "startsWith(github.ref, 'refs/tags/')"
BUILD_LINE = "    runs-on: [self-hosted, hz-publish]\n    timeout-minutes: 30"
DIGEST_CHECK = """echo "$SHA256  $(ls | grep -v '\\.sha256$')" | sha256sum --strict -c -"""
SIGNING_ACTIONS = [
    "actions/download-artifact",
    "actions/attest-build-provenance",
    "softprops/action-gh-release",
]
INSTALLS = [
    "python -m pip install --no-deps --require-hashes -r tools/verifier-build-requirements.txt",
    "python -m pip install --no-deps --require-hashes -r verifier-reqs.txt",
]
OTHER_UV = re.compile(r"setup-uv|astral|pipx|curl|wget|cargo|brew|apt-get")
UV_PIN = re.compile(r"^uv==[\d.]+(?: \\\n    --hash=sha256:[0-9a-f]{64})+$", re.M)


def assert_only_the_digest_checked_file_is_signed(text: str) -> None:
    jobs = yaml.safe_load(text)["jobs"]
    build, release = jobs["build"], jobs["release"]
    assert build.get("permissions") == {"contents": "read"}, "the build job can sign or release"
    assert build.get("outputs") == {"sha256": "${{ steps.stage.outputs.sha256 }}"}
    assemble, *rest = [step for step in release["steps"] if "run" in step]
    assert not rest, "the signing job runs more than the digest check"
    assert assemble["env"] == {"SHA256": "${{ needs.build.outputs.sha256 }}"}
    assert DIGEST_CHECK in assemble["run"], "the signing job does not check the digest"
    used = [step["uses"].split("@")[0] for step in release["steps"] if "uses" in step]
    assert used == SIGNING_ACTIONS, used


def assert_uv_is_hash_locked(verifier: str, publish: str) -> None:
    pins = UV_PIN.findall(verifier)
    assert len(pins) == 1, "the verifier build has no hash-locked uv"
    assert pins == UV_PIN.findall(publish), "the two release builds pin another uv"


def assert_signed_bytes_stay_on_the_release_runner(text: str) -> None:
    jobs = yaml.safe_load(text)["jobs"]
    runners = {name: job["runs-on"] for name, job in jobs.items()}
    assert runners == {"build": RELEASE_RUNNER, "release": RELEASE_RUNNER}, runners
    open_to_all = [name for name, job in jobs.items() if job.get("if") != TAG_ONLY]
    assert not open_to_all, f"another ref can start {open_to_all} on the release runner"


def assert_verifier_workflow_hardened(text: str) -> None:
    assert "pip install --upgrade pip" not in text, "unpinned pip upgrade forbidden"
    assert not OTHER_UV.search(text), "uv must come from the hash-locked build requirements"
    assert "--no-emit-project" in text, "uv export must pass --no-emit-project so -e ./python is not emitted"
    assert "--frozen" in text, "uv export must pass --frozen"

    pip_lines = [line.strip() for line in text.splitlines() if "pip install" in line]
    assert pip_lines, "expected at least one pip install command"
    for line in pip_lines:
        assert "--require-hashes" in line, f"pip install without --require-hashes: {line}"
        assert "--no-deps" in line, f"pip install without --no-deps: {line}"

    assert pip_lines == INSTALLS, "only the two hash-locked lists are installed, the tools first"
    assert "--paths ./python/src" in text, "pyinstaller must load ./python/src without unpinned pip install ./python"
    assert "--add-data python/src/asqav/sdk_constants.json:asqav" in text, (
        "pyinstaller must bundle sdk_constants.json so the compiled verifier binary starts cleanly"
    )
    assert "sha256sum" in text and "SHA256SUMS" in text, "release must generate and verify SHA256SUMS"
    assert "actions/attest-build-provenance@" in text, "release must attest build provenance"
    assert "id-token: write" in text, "attestation requires id-token: write"
    assert "attestations: write" in text, "attestation requires attestations: write"
    assert "retention-days:" in text, "artifact upload must bound retention-days"


def test_build_verifier_binary_workflow_hardened() -> None:
    assert_verifier_workflow_hardened(WORKFLOW.read_text(encoding="utf-8"))


def test_signed_binary_is_built_on_the_release_runner() -> None:
    assert_signed_bytes_stay_on_the_release_runner(WORKFLOW.read_text(encoding="utf-8"))


def test_signing_job_takes_only_the_digest_checked_file() -> None:
    assert_only_the_digest_checked_file_is_signed(WORKFLOW.read_text(encoding="utf-8"))


def test_both_release_builds_pin_the_same_uv() -> None:
    assert_uv_is_hash_locked(BUILD_REQS.read_text(), PUBLISH_REQS.read_text())


@pytest.mark.parametrize("left", [0, 3])
def test_negctl_a_missing_uv_hash_fails(left: int) -> None:
    # NEGCTL: the uv of the verifier list loses one of its hashes, or all
    text = BUILD_REQS.read_text(encoding="utf-8")
    (pin,) = UV_PIN.findall(text) or ["no uv"]
    name, *hashes = pin.split(" \\\n")
    assert len(hashes) == 4, pin
    bad = text.replace(pin, " \\\n".join([name, *hashes[:left]]))
    with pytest.raises(AssertionError, match="another uv" if left else "no hash-locked uv"):
        assert_uv_is_hash_locked(bad, PUBLISH_REQS.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("old", "new", "named"),
    [
        ("      contents: read\n", "      contents: read\n      id-token: write\n", "can sign"),
        (DIGEST_CHECK, "sha256sum -c *.sha256", "does not check the digest"),
        ("      - name: Attest", "      - run: ./tool\n      - name: Attest", "runs more"),
    ],
)
def test_negctl_a_signing_job_that_trusts_the_build_fails(old, new, named) -> None:
    # NEGCTL: one right, one check or one step differs from the shipped workflow
    good = WORKFLOW.read_text(encoding="utf-8")
    assert good.count(old) == 1, old
    with pytest.raises(AssertionError, match=named):
        assert_only_the_digest_checked_file_is_signed(good.replace(old, new))


def test_uv_is_installed_before_it_exports_the_lock() -> None:
    text = WORKFLOW.read_text(encoding="utf-8")
    assert INSTALLS[0] in text, "the hash-locked tools are not installed"
    assert text.index(INSTALLS[0]) < text.index("uv export"), "uv export runs before its install"


@pytest.mark.parametrize(
    ("old", "new", "named"),
    [
        (BUILD_LINE, BUILD_LINE.replace("hz-publish", "hz-ci-light"), "hz-ci-light"),
        (f"    if: {TAG_ONLY}\n{BUILD_LINE}", BUILD_LINE, "another ref can start"),
        (f"{TAG_ONLY}\n{BUILD_LINE}", f"{ANY_TAG}\n{BUILD_LINE}", "another ref can start"),
    ],
)
def test_negctl_a_binary_from_another_runner_or_a_branch_fails(old, new, named) -> None:
    # NEGCTL: only the runner or only the tag condition of the build job changes
    good = WORKFLOW.read_text(encoding="utf-8")
    assert good.count(old) == 1, old
    with pytest.raises(AssertionError, match=named):
        assert_signed_bytes_stay_on_the_release_runner(good.replace(old, new))


def test_negctl_uv_from_an_action_fails() -> None:
    # NEGCTL: one more step brings a uv that no hash in the repository covers
    good = WORKFLOW.read_text(encoding="utf-8")
    step = "      - name: Write the build entry point\n"
    assert good.count(step) == 1
    bad = good.replace(step, "      - uses: astral-sh/setup-uv@v10\n" + step)
    with pytest.raises(AssertionError, match="uv must come from"):
        assert_verifier_workflow_hardened(bad)


def test_verifier_build_requirements_fully_pinned_and_hashed() -> None:
    assert BUILD_REQS.is_file(), "tools/verifier-build-requirements.txt must exist"
    text = BUILD_REQS.read_text(encoding="utf-8")
    assert "pyinstaller==6.13.0" in text
    packages = re.findall(r"^([A-Za-z0-9_.-]+)==([A-Za-z0-9_.-]+)", text, re.M)
    assert len(packages) >= 3, f"expected pinned pyinstaller closure, got {packages}"
    for block in re.split(r"\n(?=[A-Za-z0-9_.-]+==)", text.strip()):
        assert "--hash=sha256:" in block, f"package missing sha256 hash: {block.splitlines()[0]}"


def test_negctl_pip_install_without_require_hashes_fails() -> None:
    # NEGCTL: a pip install line without --require-hashes is refused by name
    good = WORKFLOW.read_text(encoding="utf-8")
    bad = good.replace("--require-hashes", "")
    assert bad != good
    with pytest.raises(AssertionError, match="--require-hashes"):
        assert_verifier_workflow_hardened(bad)


def test_negctl_uv_export_without_no_emit_project_fails() -> None:
    # NEGCTL: an export that emits the project itself is refused by name
    good = WORKFLOW.read_text(encoding="utf-8")
    bad = good.replace("--no-emit-project", "")
    assert bad != good
    with pytest.raises(AssertionError, match="--no-emit-project"):
        assert_verifier_workflow_hardened(bad)


def test_negctl_missing_sha256sums_or_attestation_fails() -> None:
    # NEGCTL: a release without checksums or without attestation is refused by name
    good = WORKFLOW.read_text(encoding="utf-8")
    no_sums = good.replace("SHA256SUMS", "NONE")
    assert no_sums != good
    with pytest.raises(AssertionError, match="SHA256SUMS"):
        assert_verifier_workflow_hardened(no_sums)
    no_attest = good.replace("actions/attest-build-provenance@", "actions/noop@")
    assert no_attest != good
    with pytest.raises(AssertionError, match="attest-build-provenance"):
        assert_verifier_workflow_hardened(no_attest)


def test_negctl_missing_sdk_constants_add_data_fails() -> None:
    # NEGCTL: a build that leaves sdk_constants.json out is refused by name
    good = WORKFLOW.read_text(encoding="utf-8")
    bad = good.replace("--add-data python/src/asqav/sdk_constants.json:asqav", "")
    assert bad != good
    with pytest.raises(AssertionError, match="sdk_constants.json"):
        assert_verifier_workflow_hardened(bad)
