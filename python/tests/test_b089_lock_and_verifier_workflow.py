"""Verify uv.lock extras (1437) and verifier workflow supply-chain controls (q-3m1e5)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = ROOT / ".github" / "workflows" / "build-verifier-binary.yml"
BUILD_REQS = ROOT / "tools" / "verifier-build-requirements.txt"


def assert_verifier_workflow_hardened(text: str) -> None:
    assert "pip install --upgrade pip" not in text, "unpinned pip upgrade forbidden"
    assert "astral-sh/setup-uv@" in text, "build-verifier-binary.yml must install pinned astral-sh/setup-uv"
    assert "--no-emit-project" in text, "uv export must pass --no-emit-project so -e ./python is not emitted"
    assert "--frozen" in text, "uv export must pass --frozen"

    pip_lines = [line.strip() for line in text.splitlines() if "pip install" in line]
    assert pip_lines, "expected at least one pip install command"
    for line in pip_lines:
        assert "--require-hashes" in line, f"pip install without --require-hashes: {line}"
        assert "--no-deps" in line, f"pip install without --no-deps: {line}"

    assert "tools/verifier-build-requirements.txt" in text, "must install hash-locked pyinstaller requirements"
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
