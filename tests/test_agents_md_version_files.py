"""Verify tracked AGENTS.md release rules and version-file parity (asqav/1243)."""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGENTS_MD = ROOT / "AGENTS.md"
CI_WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"

EXPECTED_FILES = (
    "typescript/package.json",
    "python/pyproject.toml",
    "python/src/asqav/__init__.py",
    "typescript/src/userAgent.ts",
    "CHANGELOG.md",
)

FORBIDDEN_MONTHS = (
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
)


def parse_governed_paths(text: str) -> list[str]:
    return [
        p for p in re.findall(r"`([A-Za-z0-9_./-]+)`", text)
        if p in EXPECTED_FILES
    ]


def read_versions(repo_root: Path, paths: list[str]) -> dict[str, str]:
    versions: dict[str, str] = {}
    for rel in paths:
        full = repo_root / rel
        assert full.is_file(), f"governed file missing: {rel}"
        content = full.read_text(encoding="utf-8")
        if rel == "typescript/package.json":
            versions[rel] = json.loads(content)["version"]
        elif rel == "python/pyproject.toml":
            m = re.search(r'^version\s*=\s*"([^"]+)"', content, re.M)
            assert m, f"version not found in {rel}"
            versions[rel] = m.group(1)
        elif rel == "python/src/asqav/__init__.py":
            m = re.search(r'^__version__\s*=\s*"([^"]+)"', content, re.M)
            assert m, f"__version__ not found in {rel}"
            versions[rel] = m.group(1)
        elif rel == "typescript/src/userAgent.ts":
            m = re.search(r'export const SDK_VERSION\s*=\s*"([^"]+)"', content)
            assert m, f"SDK_VERSION not found in {rel}"
            versions[rel] = m.group(1)
        elif rel == "CHANGELOG.md":
            release_ver = None
            for m in re.finditer(r"^## \[([^]]+)\]", content, re.M):
                candidate = m.group(1).strip()
                if candidate.lower() == "unreleased":
                    continue
                release_ver = candidate
                break
            assert release_ver, f"top release heading not found in {rel}"
            versions[rel] = release_ver
        else:
            raise AssertionError(f"unhandled governed file in read_versions: {rel}")
    return versions


def check_agents_md_and_versions(repo_root: Path) -> None:
    agents = repo_root / "AGENTS.md"
    assert agents.is_file(), "AGENTS.md must exist at repo root"
    text = agents.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert len(lines) <= 40, f"AGENTS.md exceeds 40 lines ({len(lines)})"
    for banned in ("Muse", "LEAD", *FORBIDDEN_MONTHS):
        assert banned not in text, f"AGENTS.md must not contain {banned!r}"
    assert "CONTRIBUTING.md" in text
    paths = parse_governed_paths(text)
    assert set(paths) == set(EXPECTED_FILES), f"missing governed paths: {set(EXPECTED_FILES) - set(paths)}"
    versions = read_versions(repo_root, paths)
    assert set(versions.keys()) == set(EXPECTED_FILES), (
        f"read_versions missed governed files: {set(EXPECTED_FILES) - set(versions.keys())}"
    )
    assert len(set(versions.values())) == 1, f"version mismatch across governed files: {versions}"


def _copy_governed_fixture(dst_root: Path) -> None:
    (dst_root / "AGENTS.md").write_text(AGENTS_MD.read_text(encoding="utf-8"), encoding="utf-8")
    for rel in EXPECTED_FILES:
        dst = dst_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text((ROOT / rel).read_text(encoding="utf-8"), encoding="utf-8")


class TestAgentsMdVersionFiles(unittest.TestCase):
    def test_governed_files_exist_and_agree(self) -> None:
        tracked = subprocess.run(
            ["git", "ls-files", "AGENTS.md"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        assert tracked.stdout.strip() == "AGENTS.md", "AGENTS.md must be tracked in git"
        check_agents_md_and_versions(ROOT)

    def test_ci_yml_runs_agents_md_version_files(self) -> None:
        text = CI_WORKFLOW.read_text(encoding="utf-8")
        job_match = re.search(
            r"(?ms)^  agents-md-parity:\n(.*?)(?=^  [A-Za-z0-9_-]+:|\Z)",
            text,
        )
        assert job_match, "ci.yml must define top-level job agents-md-parity"
        assert "python -m unittest discover -s tests -p test_agents_md_version_files.py" in job_match.group(1), (
            "agents-md-parity job must execute test_agents_md_version_files.py"
        )
        ci_ok_match = re.search(r"(?ms)^  ci-ok:\n(.*?)\Z", text)
        assert ci_ok_match, "ci.yml must define ci-ok gate"
        ci_ok_block = ci_ok_match.group(1)
        assert re.search(r"needs:\s*\[[^\]]*\bagents-md-parity\b[^\]]*\]", ci_ok_block), (
            "ci-ok needs list must include agents-md-parity"
        )
        assert "agents-md-parity always ${{ needs.agents-md-parity.result }}" in ci_ok_block, (
            "ci-ok RESULTS table must gate agents-md-parity as always"
        )

    def test_negctl_missing_agents_md_fails(self) -> None:
        # NEGCTL: a repository without AGENTS.md is refused
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(AssertionError, "AGENTS.md must exist"):
                check_agents_md_and_versions(Path(tmp))

    def test_negctl_mismatched_version_fails(self) -> None:
        # NEGCTL: one package file with another version is refused
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _copy_governed_fixture(tmp_path)
            pkg = tmp_path / "typescript/package.json"
            data = json.loads(pkg.read_text(encoding="utf-8"))
            data["version"] = "9.9.9-drift"
            pkg.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "version mismatch"):
                check_agents_md_and_versions(tmp_path)

    def test_changelog_with_unreleased_section_matches_top_release(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _copy_governed_fixture(tmp_path)
            changelog = tmp_path / "CHANGELOG.md"
            original = changelog.read_text(encoding="utf-8")
            with_unreleased, count = re.subn(
                r"^(## \[)",
                "## [Unreleased]\n\n### Added\n- Pending change\n\n\\1",
                original,
                count=1,
                flags=re.M,
            )
            assert count == 1, "expected a release heading in CHANGELOG.md"
            changelog.write_text(with_unreleased, encoding="utf-8")
            check_agents_md_and_versions(tmp_path)

    def test_negctl_mismatched_changelog_version_fails(self) -> None:
        # NEGCTL: a changelog whose top release has another version is refused
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _copy_governed_fixture(tmp_path)
            changelog = tmp_path / "CHANGELOG.md"
            original = changelog.read_text(encoding="utf-8")
            drifted, count = re.subn(
                r"^## \[(?![Uu]nreleased\])[^]]+\]",
                "## [9.9.9-drift]",
                original,
                count=1,
                flags=re.M,
            )
            assert count == 1, "expected a top release heading in CHANGELOG.md"
            assert drifted != original
            changelog.write_text(drifted, encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "version mismatch"):
                check_agents_md_and_versions(tmp_path)

    def test_negctl_changelog_unreleased_with_drifted_release_fails(self) -> None:
        # NEGCTL: an Unreleased heading does not hide a release with another version
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            _copy_governed_fixture(tmp_path)
            changelog = tmp_path / "CHANGELOG.md"
            original = changelog.read_text(encoding="utf-8")
            drifted, count = re.subn(
                r"^## \[(?![Uu]nreleased\])[^]]+\]",
                "## [Unreleased]\n\n### Added\n- Pending change\n\n## [9.9.9-drift]",
                original,
                count=1,
                flags=re.M,
            )
            assert count == 1, "expected a top release heading in CHANGELOG.md"
            assert drifted != original
            changelog.write_text(drifted, encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "version mismatch"):
                check_agents_md_and_versions(tmp_path)


if __name__ == "__main__":
    unittest.main()
