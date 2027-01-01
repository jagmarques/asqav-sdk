# Copyright 2026 Asqav
# SPDX-License-Identifier: Apache-2.0
"""The npm release packs once, attests those bytes and only stages them."""

from __future__ import annotations

import hashlib
import os
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
WORKFLOWS = ROOT / ".github" / "workflows"
TOOL = ROOT / "tools" / "stage-npm-tarball.sh"
TARBALL_OUTPUT = "${{ steps.pack.outputs.tarball }}"
STAGE_ID = "0b6f3c1e-8f5d-4f0a-9c37-5f2f6f1f7a10"
STAGED = f"+ @asqav/sdk@9.9.9 (staged with id {STAGE_ID})"
# A stand-in for npm: it logs each call and serves the file it was told to
FAKE_NPM = """#!/usr/bin/env bash
echo "$*" >> "$CALLS"
echo "identity=${ACTIONS_ID_TOKEN_REQUEST_URL:-none}" >> "$CALLS"
case "$1 $2" in
  "stage publish") echo "$STAGE_OUTPUT"; exit "$STAGE_EXIT" ;;
  "stage download") [ -f "$SERVED" ] && cp "$SERVED" "asqav-sdk-9.9.9-$3.tgz" ;;
  *) exit 64 ;;
esac
"""


def _steps() -> list[dict]:
    doc = yaml.safe_load((WORKFLOWS / "publish.yml").read_text(encoding="utf-8"))
    return doc["jobs"]["publish-typescript"]["steps"]


def _index(marker: str) -> int:
    """The one step that runs or uses the marker."""
    steps = _steps()
    texts = [f"{s.get('run', '')} {s.get('uses', '')}" for s in steps]
    found = [i for i, text in enumerate(texts) if marker in text]
    assert len(found) == 1, f"{marker}: steps {found}"
    return found[0]


def test_the_packed_tarball_is_attested_and_staged() -> None:
    pack = _index("npm pack --silent")
    attest = _index("actions/attest-build-provenance@")
    stage = _index("tools/stage-npm-tarball.sh")
    assert pack < attest < stage
    steps = _steps()
    assert steps[pack]["id"] == "pack"
    assert steps[attest]["with"] == {"subject-path": TARBALL_OUTPUT}
    assert steps[stage]["run"] == 'tools/stage-npm-tarball.sh "$TARBALL" "$SHA256"'
    assert steps[stage]["env"] == {
        "TARBALL": TARBALL_OUTPUT,
        "SHA256": "${{ steps.pack.outputs.sha256 }}",
        "NODE_AUTH_TOKEN": "${{ secrets.NPM_STAGE_TOKEN }}",
    }


def test_no_step_can_leave_the_stage_out() -> None:
    assert [s for s in _steps() if "if" in s or "continue-on-error" in s] == []


def test_no_workflow_publishes_to_npm_directly() -> None:
    for path in sorted(WORKFLOWS.glob("*.y*ml")):
        text = path.read_text(encoding="utf-8")
        assert "npm publish" not in text, path.name
        assert "secrets.NPM_TOKEN" not in text, path.name


def _stage(
    tmp_path: Path, served: bytes | None, output: str = STAGED, code: int = 0, packed: bytes = b"ok"
) -> tuple[subprocess.CompletedProcess[str], list[str]]:
    """Run the tool on a tarball of b"ok" with the stand-in for npm."""
    assert TOOL.is_file(), "the release has no stage tool"
    fake = tmp_path / "bin" / "npm"
    fake.parent.mkdir()
    fake.write_text(FAKE_NPM, encoding="utf-8")
    fake.chmod(0o755)
    tarball = tmp_path / "asqav-sdk-9.9.9.tgz"
    tarball.write_bytes(packed)
    if served is not None:
        (tmp_path / "served").write_bytes(served)
    calls = tmp_path / "calls"
    calls.touch()
    env = os.environ | {
        "PATH": f"{fake.parent}:{os.environ['PATH']}",
        "CALLS": str(calls),
        "SERVED": str(tmp_path / "served"),
        "STAGE_OUTPUT": output,
        "STAGE_EXIT": str(code),
        "ACTIONS_ID_TOKEN_REQUEST_URL": "https://token.example",
    }
    command = [str(TOOL), str(tarball), hashlib.sha256(b"ok").hexdigest()]
    done = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
    return done, calls.read_text(encoding="utf-8").splitlines()


def test_the_same_bytes_pass_and_npm_gets_no_identity(tmp_path: Path) -> None:
    done, calls = _stage(tmp_path, b"ok")
    assert done.returncode == 0, done.stderr
    assert calls == [
        f"stage publish {tmp_path / 'asqav-sdk-9.9.9.tgz'} --access public",
        "identity=none",
        f"stage download {STAGE_ID}",
        "identity=none",
    ]


def test_negctl_other_staged_bytes_are_refused(tmp_path: Path) -> None:
    # NEGCTL: the registry serves one byte more than was packed
    done, _ = _stage(tmp_path, b"ok\n")
    assert done.returncode == 1
    assert f"Stage {STAGE_ID} holds other bytes: reject it" in done.stderr


def test_negctl_a_tarball_changed_after_the_attestation_is_not_staged(tmp_path: Path) -> None:
    # NEGCTL: the file has one byte more than the digest of the pack step
    done, calls = _stage(tmp_path, b"ok\n", packed=b"ok\n")
    assert (done.returncode, calls) == (1, [])
    assert "is not the attested tarball" in done.stderr


def test_negctl_a_stage_that_can_not_be_read_back_is_refused(tmp_path: Path) -> None:
    done, _ = _stage(tmp_path, None)
    assert done.returncode == 1
    assert f"Stage {STAGE_ID} can not be read back: reject it" in done.stderr


@pytest.mark.parametrize(
    "output", ["+ @asqav/sdk@9.9.9 (staged)", "+ @asqav/sdk@9.9.9", f"{STAGED} twice"]
)
def test_negctl_a_stage_without_an_id_is_refused(tmp_path: Path, output: str) -> None:
    done, calls = _stage(tmp_path, b"ok", output=output)
    assert done.returncode == 1
    assert "npm names no stage id" in done.stderr
    assert len(calls) == 2


def test_negctl_a_refused_stage_ends_the_release(tmp_path: Path) -> None:
    done, calls = _stage(tmp_path, b"ok", code=1)
    assert done.returncode == 1
    assert calls[0].startswith("stage publish ") and len(calls) == 2
