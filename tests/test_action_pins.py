"""Action pins: outside actions run by full commit hash, and CI checks that."""

import contextlib
import importlib.util
import io
from pathlib import Path
import re
import subprocess
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("pins", ROOT / "tools/check_action_pins.py")
pins = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pins)
HASH = "11d5960a326750d5838078e36cf38b85af677262"
GOOD = f"      - uses: actions/checkout@{HASH} # v4.4.0"


def problems(text):
    return [problem for _, _, problem, _ in pins.scan(text) if problem]


def run(root):
    """(exit code, output) of the command on a folder."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = pins.main([str(root)])
    return code, out.getvalue()


class RepositoryTests(unittest.TestCase):
    def test_every_outside_action_here_is_pinned(self):
        code, output = run(ROOT)
        self.assertEqual(code, 0, output)

    def test_both_published_actions_are_in_the_scan(self):
        files = {str(name) for name in pins.action_files(ROOT)}
        self.assertLessEqual({"github-action/action.yml", "github-action-risk-acceptance/action.yml",
                              ".github/workflows/publish.yml"}, files)

    def test_ci_runs_the_check_and_requires_it(self):
        ci = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
        job = re.search(r"^  action-pins:\n((?:    .*\n)+)", ci, re.M)
        self.assertIsNotNone(job, "ci.yml has no action-pins job")
        self.assertIn("      - run: python tools/check_action_pins.py\n", job.group(1))
        self.assertNotRegex(job.group(1), r"(?m)^    (if|needs|continue-on-error):")
        self.assertRegex(ci, r"(?m)^    needs: \[changes, .*\baction-pins\b.*\]$")
        self.assertIn("action-pins always ${{ needs.action-pins.result }}\n", ci)


class ScanTests(unittest.TestCase):
    def test_control_pinned_local_and_digest_forms_pass(self):
        for line in (GOOD, "- uses: ./github-action", f"- uses: 'a/b/c/d.yml@{HASH}' # v1.2.3",
                     f"- uses: docker://alpine:3@sha256:{'a' * 64}", "- run: echo statuses: x",
                     "  # - uses: actions/checkout@v4"):
            self.assertEqual(problems(line), [], line)

    def test_movable_names_are_caught(self):
        for ref in ("actions/checkout@v4", "actions/checkout@main", "actions/checkout", "a/b@release/v1",
                    f"a/b@{HASH[:39]}", f"a/b@{HASH}0", "docker://alpine:3", "./../other", "a/b@${{ x }}"):
            self.assertEqual(len(problems(f"- uses: {ref} # v1.2.3")), 1, ref)

    def test_a_hash_without_an_exact_release_is_caught(self):
        for tail in ("", " # v4", " # pinned"):
            self.assertEqual(problems(f"- uses: a/b@{HASH}{tail}"),
                             ["has no release comment such as # v1.2.3"], tail)

    def test_other_yaml_spellings_do_not_hide_an_action(self):
        for text in ('- "uses": a/b@v4', "- uses : a/b@v4", "- {name: 'x # y', uses: a/b@v4}",
                     "- uses:\n    a/b@v4", "- uses: >-\n    a/b@v4", "- uses: *step", "- uses: &x a/b@v4",
                     "- ? uses\n  : a/b@v4", "- *key : a/b@v4", r'- "\u0075ses": a/b@v4',
                     "# note\u2028- uses: a/b@v4", f"- {{uses: a/b@{HASH}, uses: a/b@v4}} # v1.2.3"):
            self.assertTrue(problems(text), text)


class CommandTests(unittest.TestCase):
    def tree(self, files):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        subprocess.run(["git", "init", "-q", folder.name], check=True)
        for name, text in files.items():
            path = Path(folder.name, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        subprocess.run(["git", "add", "-A"], cwd=folder.name, check=True)
        return folder.name

    def test_one_loose_action_fails_with_its_place(self):
        root = self.tree({".github/workflows/a.yml": GOOD + "\n", "x/action.yaml": "- uses: a/b@v1\n"})
        self.assertEqual(run(root), (1, "x/action.yaml:1: a/b@v1 is not pinned to a full commit hash\n"
                                        "check_action_pins: 1 of 2 outside actions pinned, 2 files\n"))

    def test_nothing_to_check_is_not_a_pass(self):
        self.assertEqual(run(self.tree({"README.md": "x"}))[0], 2)

    def test_negctl_one_movable_action_in_this_repository_is_caught(self):
        # NEGCTL: the real files with a single pin moved back to its tag
        files = {str(name): (ROOT / name).read_text(encoding="utf-8") for name in pins.action_files(ROOT)}
        self.assertEqual(run(self.tree(files))[0], 0)
        publish = ".github/workflows/publish.yml"
        loose, count = re.subn(r"(pypi-publish)@.*", r"\1@release/v1", files[publish])
        self.assertEqual(count, 1)
        code, output = run(self.tree({**files, publish: loose}))
        self.assertEqual(code, 1)
        self.assertIn("pypa/gh-action-pypi-publish@release/v1 is not pinned", output)

    def test_a_hash_that_is_not_its_release_is_caught(self):
        pin = ("a/b", HASH, "v1.2.3")
        self.assertEqual(pins.moved([pin], lambda repo, tag: HASH), [])
        self.assertEqual(len(pins.moved([pin], lambda repo, tag: "f" * 40)), 1)
        self.assertEqual(len(pins.moved([pin], lambda repo, tag: None)), 1)

    def test_an_annotated_tag_gives_its_commit_not_its_own_hash(self):
        listing = f"{'e' * 40}\trefs/tags/v1.2.3\n{HASH}\trefs/tags/v1.2.3^{{}}\n"
        for text, expected in ((listing, HASH), ("", None)):
            done = subprocess.CompletedProcess([], 0, stdout=text)
            with mock.patch.object(pins.subprocess, "run", return_value=done):
                self.assertEqual(pins.tag_commit("a/b", "v1.2.3"), expected)


if __name__ == "__main__":
    unittest.main()
