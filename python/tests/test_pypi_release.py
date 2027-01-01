"""The PyPI upload takes only the files of the build and only signed ones."""

from __future__ import annotations

import base64
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools" / "pypi_release.py"
PUBLISH = ROOT / ".github" / "workflows" / "publish.yml"
SIGNER = Path(__file__).parent / "fixtures" / "pypi-signer-0.10.15.txt"
# The run that released 0.10.15, as its public certificate names it
REF = "refs/tags/py-v0.10.15"
COMMIT = "75544a7d246cc0879ba4e389037ce45f15765015"
SDIST, WHEEL = "asqav-0.10.15.tar.gz", "asqav-0.10.15-py3-none-any.whl"
TOKEN = "ACTIONS_ID_TOKEN_REQUEST_TOKEN"
# Stand-ins log each call, and the signer leaves out the file named in UNSIGNED
FAKE_SIGNER = """#!/bin/sh
echo "pypi-attestations $*" >> "$CALLS"
if [ "$1" = verify ]; then exit "${VERIFY_EXIT:-0}"; fi
shift
for f; do
  case "$f" in *"${UNSIGNED:-nothing}") ;; *) cp "$ATTESTATION" "$f.publish.attestation" ;; esac
done
"""
FAKE_UV = '#!/bin/sh\necho "uv $* key=${UV_PUBLISH_TOKEN:-none}" >> "$CALLS"\n'


def _tool():
    assert TOOL.is_file(), "no tool checks the PyPI files"
    spec = importlib.util.spec_from_file_location("pypi_release", TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _attestation() -> dict:
    certificate = SIGNER.read_text(encoding="utf-8").strip()
    return {"verification_material": {"certificate": certificate}}


class Release:
    """A downloaded build, stand-ins for both programs, and a PyPI that shows it."""

    def __init__(self, folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.tool = _tool()
        self.root, self.calls = folder / "release", folder / "calls"
        (self.root / "dist").mkdir(parents=True)
        for name in (f"dist/{SDIST}", f"dist/{WHEEL}", "sbom.cdx.json"):
            (self.root / name).write_text(name, encoding="utf-8")
        digests = {
            path.relative_to(self.root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in self.root.rglob("*.*")
        }
        sums = "\n".join(f"{digest}  {name}" for name, digest in digests.items())
        self.shown = [
            {"filename": name, "digests": {"sha256": digests[f"dist/{name}"]}}
            for name in (SDIST, WHEEL)
        ]
        self.provenance = {
            "attestation_bundles": [
                {"publisher": dict(self.tool.PUBLISHER), "attestations": [_attestation()]}
            ]
        }
        (folder / "attestation").write_text(json.dumps(_attestation()), encoding="utf-8")
        for name, text in (("pypi-attestations", FAKE_SIGNER), ("uv", FAKE_UV)):
            (folder / name).write_text(text, encoding="utf-8")
            (folder / name).chmod(0o755)
        self.calls.touch()
        env = {
            "PATH": f"{folder}:/usr/bin:/bin",
            "CALLS": str(self.calls),
            "ATTESTATION": str(folder / "attestation"),
            "GITHUB_REF": REF,
            "GITHUB_SHA": COMMIT,
            "SHA256SUMS": sums,
            "UV_PUBLISH_TOKEN": "pypi-key",
        }
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        monkeypatch.setattr(self.tool, "fetch", self._fetch)

    def _fetch(self, url: str) -> dict:
        if url.endswith("/pypi/asqav/0.10.15/json"):
            return {"urls": self.shown}
        assert url.startswith("https://pypi.org/integrity/asqav/0.10.15/asqav-0.10.15")
        return self.provenance

    def run(self, action: str) -> list[str]:
        self.tool.main([action, str(self.root)])
        return self.logged()

    def logged(self) -> list[str]:
        return self.calls.read_text(encoding="utf-8").splitlines()

    def refused(self, action: str, match: str) -> None:
        with pytest.raises(SystemExit, match=match):
            self.run(action)

    def nothing_left(self) -> bool:
        return not [line for line in self.logged() if line.startswith("uv ")]


@pytest.fixture
def release(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Release:
    return Release(tmp_path, monkeypatch)


def test_the_upload_signs_checks_and_sends_both_files(release: Release) -> None:
    wheel, sdist = (str(release.root / "dist" / name) for name in (WHEEL, SDIST))
    signed = f"{wheel}.publish.attestation {sdist}.publish.attestation"
    sign, verify, send, *read = release.run("upload")
    assert sign == f"pypi-attestations sign {wheel} {sdist}"
    assert verify == (
        "pypi-attestations verify attestation --identity https://github.com/jagmarques/asqav-sdk"
        f"/.github/workflows/publish.yml@{REF} {wheel} {sdist}"
    )
    # uv sends no attestation that is not named here, and gets no key
    assert send == (
        f"uv publish --no-config --trusted-publishing always {wheel} {sdist} {signed} key=none"
    )
    assert [line.split()[:3] for line in read] == [["pypi-attestations", "verify", "pypi"]] * 2
    assert [line.split()[-1] for line in read] == [wheel, sdist]


def test_the_check_runs_no_program(release: Release) -> None:
    assert release.run("check") == []


def _change(release: Release) -> None:
    (release.root / "dist" / WHEEL).write_text("other bytes", encoding="utf-8")


def _add(release: Release) -> None:
    (release.root / "dist" / "asqav-0.10.14.tar.gz").write_text("old", encoding="utf-8")


def _remove(release: Release) -> None:
    (release.root / "sbom.cdx.json").unlink()


@pytest.mark.parametrize("action", ["check", "upload"])
@pytest.mark.parametrize("break_it", [_change, _add, _remove])
def test_negctl_other_files_than_the_build_are_refused(release, action, break_it) -> None:
    # NEGCTL: one file differs, is new or is gone
    break_it(release)
    release.refused(action, "not the files of the build")
    assert release.logged() == []


@pytest.mark.parametrize(
    "ref, named",
    [
        ("refs/tags/py-v0.10.16", "names other files"),
        ("refs/heads/py-v0.10.15", "no tag of a Python release"),
    ],
)
def test_negctl_a_build_of_another_version_is_refused(release, monkeypatch, ref, named) -> None:
    # NEGCTL: only the ref differs
    monkeypatch.setenv("GITHUB_REF", ref)
    release.refused("upload", named)
    assert release.logged() == []


@pytest.mark.parametrize("name", [SDIST, WHEEL])
def test_negctl_a_file_without_attestation_stops_the_upload(release, monkeypatch, name) -> None:
    # NEGCTL: the signer reports success but wrote one attestation of two
    monkeypatch.setenv("UNSIGNED", name)
    release.refused("upload", "not one attestation per file")
    assert release.nothing_left()


def test_negctl_an_attestation_that_does_not_verify_stops_the_upload(release, monkeypatch) -> None:
    monkeypatch.setenv("VERIFY_EXIT", "1")
    with pytest.raises(release.tool.subprocess.CalledProcessError):
        release.run("upload")
    assert release.nothing_left()


def test_the_certificate_of_the_last_release_has_the_claims() -> None:
    _tool().check_claims(_attestation(), REF, COMMIT)


@pytest.mark.parametrize(
    "constant, value, named",
    [
        ("ENVIRONMENT", "npm", "environment"),
        ("WORKFLOW", "ci.yml", "workflow"),
        ("REPOSITORY_URL", "https://github.com/jagmarques/asqav", "repository, workflow"),
    ],
)
def test_negctl_a_signer_from_another_place_is_refused(monkeypatch, constant, value, named) -> None:
    # NEGCTL: the real certificate against one other expected value
    tool = _tool()
    monkeypatch.setattr(tool, constant, value)
    with pytest.raises(SystemExit, match=f"another {named}$"):
        tool.check_claims(_attestation(), REF, COMMIT)


def test_negctl_a_signer_of_another_commit_stops_the_upload(release, monkeypatch) -> None:
    monkeypatch.setenv("GITHUB_SHA", COMMIT[::-1])
    release.refused("upload", "another commit$")
    assert release.nothing_left()


def _no_bundle(release: Release) -> None:
    release.provenance["attestation_bundles"] = []


def _empty_bundle(release: Release) -> None:
    release.provenance["attestation_bundles"][0]["attestations"] = []


def _other_environment(release: Release) -> None:
    release.provenance["attestation_bundles"][0]["publisher"]["environment"] = None


def _other_digest(release: Release) -> None:
    release.shown = copy.deepcopy(release.shown)
    release.shown[0]["digests"]["sha256"] = "0" * 64


@pytest.mark.parametrize(
    "break_it, named",
    [
        (_no_bundle, "holds no attestation"),
        (_empty_bundle, "holds no attestation"),
        (_other_environment, "another publisher"),
        (_other_digest, "shows other files"),
    ],
)
def test_negctl_a_release_without_its_provenance_is_red(release, break_it, named) -> None:
    # NEGCTL: PyPI answers, with one part missing or changed
    break_it(release)
    release.refused("upload", named)
    assert not release.nothing_left()


def _jobs() -> dict:
    return yaml.safe_load(PUBLISH.read_text(encoding="utf-8"))["jobs"]


def _split_problems(jobs: dict) -> list[str]:
    """What lets the build reach the signature, or lets unchecked files out."""
    if "build-python" not in jobs:
        return ["one job builds and signs"]
    build, upload = jobs["build-python"], jobs["publish-python"]
    texts = [step.get("run") or step["uses"].split("@")[0] for step in upload["steps"]]
    tail = [
        "actions/download-artifact",
        "python tools/pypi_release.py check release",
        "actions/attest",
        "python tools/pypi_release.py upload release",
    ]
    checks = {
        "the build can sign": build.get("permissions") == {"contents": "read"},
        "the build is in an environment": "environment" not in build,
        "another ref can build": build.get("if") == upload.get("if"),
        "the digests come from elsewhere": upload.get("env")
        == {"SHA256SUMS": "${{ needs.build-python.outputs.sha256sums }}"},
        "the upload does not wait for the build": upload.get("needs") == "build-python",
        "the files are not checked first": texts[-4:] == tail,
        "a step can be left out": not any(
            {"if", "continue-on-error"} & set(step) for step in upload["steps"]
        ),
    }
    return [name for name, good in checks.items() if not good]


def test_the_upload_job_takes_checked_files_and_builds_nothing() -> None:
    assert _split_problems(_jobs()) == []


def test_negctl_a_split_with_one_hole_is_refused() -> None:
    # NEGCTL: each copy differs from the shipped jobs in one place
    good = _jobs()
    assert "build-python" in good, "one job builds and signs"
    signs, open_ref, soft, blind = (copy.deepcopy(good) for _ in range(4))
    signs["build-python"]["permissions"]["id-token"] = "write"
    open_ref["build-python"]["if"] = "startsWith(github.ref, 'refs/tags/')"
    soft["publish-python"]["steps"][-3]["continue-on-error"] = True
    del blind["publish-python"]["steps"][-3]
    assert [_split_problems(jobs) for jobs in (signs, open_ref, soft, blind)] == [
        ["the build can sign"],
        ["another ref can build"],
        ["a step can be left out"],
        ["the files are not checked first"],
    ]


def test_the_certificate_fixture_is_a_certificate() -> None:
    assert base64.b64decode(SIGNER.read_text(encoding="utf-8"))[:1] == b"\x30"
