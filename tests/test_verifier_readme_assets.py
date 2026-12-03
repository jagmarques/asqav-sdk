"""The verifier README names only the assets the published release carries."""

import re
import subprocess
import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "python/src/asqav/verifier/oracle/README.md"
PYPROJECT = ROOT / "python/pyproject.toml"
WORKFLOW = Path(".github/workflows/build-verifier-binary.yml")
ASSET = re.compile(r"asqav-verify-[A-Za-z0-9_.-]*[A-Za-z0-9]")
TAG_GLOB = re.compile(r"^\s+- '([^']*\*)'$", re.MULTILINE)


def unbuilt_assets(readme: str, workflow: str) -> set[str]:
    return set(ASSET.findall(readme)) - set(ASSET.findall(workflow))


def unbounded_extras(text: str) -> list[str]:
    extras = tomllib.loads(text)["project"]["optional-dependencies"]
    found = []
    for extra in ("verify", "all"):
        entries = [Requirement(e) for e in extras.get(extra, [])]
        spec = next((r.specifier for r in entries if r.name == "dilithium-py"), None)
        if spec is None or Version("1.0.0") not in spec or Version("2.0.0") in spec:
            found.append(extra)
    return found


def _git(*args: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(ROOT), *args], check=False, capture_output=True, text=True
    )
    if done.returncode:
        raise RuntimeError(done.stderr.strip() or f"git {args[0]} failed")
    return done.stdout


def release_workflow() -> str:
    globs = TAG_GLOB.findall((ROOT / WORKFLOW).read_text())
    if not globs:
        raise ValueError(f"no tag glob in {WORKFLOW}")
    tags = _git("tag", "--list", globs[0], "--sort=-v:refname").split()
    if not tags:
        raise ValueError(f"no tag matches {globs[0]}")
    return _git("show", f"{tags[0]}:{WORKFLOW.as_posix()}")


def test_readme_names_only_built_assets() -> None:
    readme = README.read_text()
    assert set(ASSET.findall(readme))
    assert unbuilt_assets(readme, release_workflow()) == set()


def test_readme_tells_users_to_check_sums_and_attestation() -> None:
    readme = README.read_text()
    assert "SHA256SUMS" in readme
    assert "gh attestation verify" in readme


def test_dilithium_bounded_in_verify_and_all() -> None:
    assert unbounded_extras(PYPROJECT.read_text()) == []


# NEGCTL: fixture text must be rejected through the same helper
def test_unbuilt_asset_fixture_rejected() -> None:
    assert unbuilt_assets("download asqav-verify-linux-arm64", release_workflow()) == {
        "asqav-verify-linux-arm64"
    }


# NEGCTL: fixture without the upper bound must name both extras
def test_unbounded_dilithium_fixture_rejected() -> None:
    fixture = """
[project.optional-dependencies]
verify = ["dilithium-py>=1.0.0"]
all = ["dilithium-py>=1.0.0"]
"""
    assert unbounded_extras(fixture) == ["verify", "all"]
