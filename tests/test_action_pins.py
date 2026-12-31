"""Action pins: outside actions run by full commit hash, and CI checks that."""

import contextlib
import importlib.util
import io
import json
import re
import subprocess
import tempfile
import unittest
from functools import cache
from pathlib import Path
from textwrap import indent
from unittest import mock

import yaml
from test_codemap import _repo

ROOT = Path(__file__).resolve().parents[1]
HASH = "11d5960a326750d5838078e36cf38b85af677262"
GOOD = f"      - uses: actions/checkout@{HASH} # v4.4.0"


@cache
def checker():
    spec = importlib.util.spec_from_file_location(
        "pins", ROOT / "tools/check_action_pins.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def problems(text):
    return [problem for _, _, problem, _ in checker().scan(text) if problem]


def workflow(steps):
    return "jobs:\n  build:\n    steps:\n" + indent(steps.lstrip(), "      ")


def composite(step):
    return "runs: {using: composite, steps: [" + step + "]}"


def run(root):
    """(exit code, output) of the command on a folder."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = checker().main([str(root)])
    return code, out.getvalue()


class RepositoryTests(unittest.TestCase):
    def test_every_outside_action_here_is_pinned(self):
        code, output = run(ROOT)
        self.assertEqual(code, 0, output)

    def test_both_published_actions_are_in_the_scan(self):
        files = {str(name) for name in checker().action_files(ROOT)}
        self.assertLessEqual(
            {
                "github-action/action.yml",
                "github-action-risk-acceptance/action.yml",
                ".github/workflows/publish.yml",
            },
            files,
        )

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
        for line in (
            GOOD,
            "- uses: ./github-action",
            f"- uses: 'a/b/c/d.yml@{HASH}' # v1.2.3",
            f"- uses: docker://alpine:3@sha256:{'a' * 64}",
            '- run: "echo statuses: x"',
            "  # - uses: actions/checkout@v4",
        ):
            self.assertEqual(problems(workflow(line)), [], line)

    def test_compact_flow_maps(self):
        pinned = '{"uses":"actions/checkout@' + HASH + '"}'
        loose = '{"uses":"actions/checkout@v4"}'
        self.assertEqual(
            checker().scan(composite(pinned) + " # v4.4.0"),
            [
                (
                    1,
                    f"actions/checkout@{HASH}",
                    None,
                    ("actions/checkout", HASH, "v4.4.0"),
                )
            ],
        )
        self.assertEqual(
            checker().scan("jobs:\n  test: {steps: [" + loose + "]}"),
            [(2, "actions/checkout@v4", "is not pinned to a full commit hash", None)],
        )

    def test_bad_values_and_invalid_yaml_fail_closed(self):
        for text in (
            "uses: []",
            "uses: {}",
            "uses:",
            "uses: [",
            "- run: echo statuses: x",
            f'uses: "a/b@{HASH} # v1.2.3"',
            "uses: ./local extra",
            f"uses: a/b@{HASH} extra # v1.2.3",
        ):
            step = text if text.startswith("- ") else "- " + text
            self.assertTrue(problems(workflow(step)), text)

    def test_alias_cycles_and_multiple_documents_do_not_hide_movable_refs(self):
        text = 'jobs: {a: {steps: &loop [*loop, {"uses":"a/b@v1"}]}}\n---\njobs: {b: {uses: c/d@v2}}'
        self.assertEqual(
            [(n, ref) for n, ref, error, _ in checker().scan(text) if error],
            [(1, "a/b@v1"), (3, "c/d@v2")],
        )

    def test_uses_data_is_not_an_action(self):
        workflow = """\
on:
  workflow_dispatch:
    inputs:
      uses: {description: example}
env: {uses: example}
jobs:
  uses:
    env: {uses: example}
    steps:
      - run: echo ok
        env: {uses: example}
      - uses: ./local
        with: {uses: example}
  caller:
    uses: ./.github/workflows/reusable.yml
    with: {uses: example}
"""
        action = """\
inputs:
  uses: {description: example}
runs:
  using: composite
  steps:
    - uses: ./local
      with: {uses: example}
      env: {uses: example}
"""
        for text in (workflow, action):
            self.assertEqual(problems(text), [])
            loose = text.replace("./local", "a/b@v1")
            self.assertEqual(problems(loose), ["is not pinned to a full commit hash"])
        self.assertEqual(
            problems(workflow.replace("./.github/workflows/reusable.yml", "a/b/workflow.yml@v1")),
            ["is not pinned to a full commit hash"],
        )

    def test_anchored_steps_and_duplicate_job_keys_remain_visible(self):
        text = """\
env: &data {uses: example}
jobs:
  one:
    steps: &steps [{uses: a/b@v1}, {run: test, env: *data}]
  two: {steps: *steps}
  three:
    uses: ./local
    uses: c/d@v2
"""
        self.assertEqual(
            [(n, ref) for n, ref, error, _ in checker().scan(text) if error],
            [(4, "a/b@v1"), (8, "c/d@v2")],
        )

    def test_only_mapping_keys_count(self):
        self.assertEqual(
            checker().scan(workflow("- run: |\n    echo uses: a/b@v1\n# uses: c/d@v2")), []
        )

    def test_movable_names_are_caught(self):
        for ref in (
            "actions/checkout@v4",
            "actions/checkout@main",
            "actions/checkout",
            "a/b@release/v1",
            f"a/b@{HASH[:39]}",
            f"a/b@{HASH}0",
            "docker://alpine:3",
            "./../other",
            "a/b@${{ x }}",
        ):
            self.assertEqual(len(problems(workflow(f"- uses: {ref} # v1.2.3"))), 1, ref)

    def test_a_hash_without_an_exact_release_is_caught(self):
        for tail in ("", " # v4", " # pinned"):
            self.assertEqual(
                problems(workflow(f"- uses: a/b@{HASH}{tail}")),
                ["has no release comment such as # v1.2.3"],
                tail,
            )

    def test_other_yaml_spellings_do_not_hide_an_action(self):
        for text in (
            '- "uses": a/b@v4',
            "- uses : a/b@v4",
            "- {name: 'x # y', uses: a/b@v4}",
            "- uses:\n    a/b@v4",
            "- uses: >-\n    a/b@v4",
            "- uses: *step",
            "- uses: &x a/b@v4",
            "- ? uses\n  : a/b@v4",
            "- *key : a/b@v4",
            r'- "\u0075ses": a/b@v4',
            "# note\u2028- uses: a/b@v4",
            f"- {{uses: a/b@{HASH}, uses: a/b@v4}} # v1.2.3",
        ):
            self.assertTrue(problems(workflow(text)), text)

    def test_negctl_the_composite_word_is_read_in_any_case(self):
        # NEGCTL: a loose action under another spelling of composite
        for word in ("Composite", "COMPOSITE"):
            text = composite("{uses: a/b@v4}").replace("composite", word)
            self.assertEqual(len(problems(text)), 1, word)

    def test_negctl_merged_job_named_uses_is_not_an_action(self):
        jobs = "jobs:\n  <<:\n    uses:\n      runs-on: ubuntu-latest\n      steps:\n"
        pinned = jobs + indent(GOOD, "  ")
        self.assertEqual(problems(pinned), [])
        loose = pinned.replace(HASH, "v4")
        self.assertEqual(problems(loose), ["is not pinned to a full commit hash"])

    def test_negctl_a_merge_key_does_not_hide_an_action(self):
        step = f"- uses: 'a/b/c/d.yml@{HASH}' # v1.2.3"
        self.assertEqual(
            checker().scan(workflow(step)),
            [(4, f"a/b/c/d.yml@{HASH}", None, ("a/b", HASH, "v1.2.3"))],
        )

        merged = workflow(f"- <<: {{uses: 'a/b/c/d.yml@{HASH}'}} # v1.2.3")
        self.assertEqual(
            checker().scan(merged),
            [(4, f"a/b/c/d.yml@{HASH}", None, ("a/b", HASH, "v1.2.3"))],
        )
        # NEGCTL: a loose action brought in by a merge key
        anchors = "x: &s {uses: a/b@v4}\ny: &l [*s]\n"
        for steps in ("- <<: *s", "- <<: [*s]", "- {name: n, <<: *s}"):
            text = anchors + workflow(steps)
            self.assertEqual(len(problems(text)), 1, steps)


class CommandTests(unittest.TestCase):
    def tree(self, files):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        return _repo(Path(folder.name), files)

    def test_tracked_nested_action_keeps_utf8(self):
        name = Path("nested/build/action.yaml")
        text = "name: implantação\nruns: {using: composite, steps: [{uses: ./local}]}\n"
        root = self.tree({str(name): text})
        self.assertEqual(checker().action_files(root), [name])
        self.assertEqual((root / name).read_bytes(), text.encode("utf-8"))
        self.assertEqual(run(root), (0, "check_action_pins: 0 of 0 outside actions pinned, 1 files\n"))

    def test_one_loose_action_fails_with_its_place(self):
        root = self.tree(
            {
                ".github/workflows/a.yml": workflow(GOOD) + "\n",
                "x/action.yaml": composite("{uses: a/b@v1}") + "\n",
            }
        )
        self.assertEqual(
            run(root),
            (
                1,
                "x/action.yaml:1: a/b@v1 is not pinned to a full commit hash\n"
                "check_action_pins: 1 of 2 outside actions pinned, 2 files\n",
            ),
        )

    def test_nothing_to_check_is_not_a_pass(self):
        self.assertEqual(run(self.tree({"README.md": "x"}))[0], 2)

    def test_negctl_compact_action_cannot_evade_ci(self):
        # NEGCTL: move the real setup pin in a compact flow map.
        action = yaml.safe_load(
            (ROOT / "github-action/action.yml").read_text(encoding="utf-8")
        )
        ref = next(step["uses"] for step in action["runs"]["steps"] if "uses" in step)
        self.assertRegex(ref, r"^actions/setup-python@[0-9a-f]{40}$")
        compact = composite(json.dumps({"uses": ref}, separators=(",", ":")))
        name = "x/action.yml"
        loose = compact.replace(ref, "actions/setup-python@v5")
        self.assertEqual(
            run(self.tree({name: loose})),
            (
                1,
                "x/action.yml:1: actions/setup-python@v5 is not pinned to a full commit hash\n"
                "check_action_pins: 0 of 1 outside actions pinned, 1 files\n",
            ),
        )
        self.assertEqual(
            run(self.tree({name: compact + " # v5.6.0"})),
            (0, "check_action_pins: 1 of 1 outside actions pinned, 1 files\n"),
        )

    def test_invalid_yaml_is_a_command_failure(self):
        code, output = run(self.tree({"broken/action.yaml": "steps: ["}))
        self.assertEqual(code, 1)
        self.assertIn("broken/action.yaml:1:", output)
        self.assertIn("invalid YAML", output)

    def test_negctl_one_movable_action_in_this_repository_is_caught(self):
        # NEGCTL: the real files with a single pin moved back to its tag
        action = (ROOT / "github-action-risk-acceptance/action.yml").read_text(
            encoding="utf-8"
        )
        self.assertRegex(action, r"uses: actions/setup-python@[0-9a-f]{40} ")
        files = {
            str(name): (ROOT / name).read_text(encoding="utf-8")
            for name in checker().action_files(ROOT)
        }
        self.assertEqual(run(self.tree(files))[0], 0)
        publish = ".github/workflows/publish.yml"
        loose, count = re.subn(r"(pypi-publish)@.*", r"\1@release/v1", files[publish])
        self.assertEqual(count, 1)
        code, output = run(self.tree({**files, publish: loose}))
        self.assertEqual(code, 1)
        self.assertIn("pypa/gh-action-pypi-publish@release/v1 is not pinned", output)

    def test_a_hash_that_is_not_its_release_is_caught(self):
        pin = ("a/b", HASH, "v1.2.3")
        self.assertEqual(checker().moved([pin], lambda repo, tag: HASH), [])
        self.assertEqual(len(checker().moved([pin], lambda repo, tag: "f" * 40)), 1)
        self.assertEqual(len(checker().moved([pin], lambda repo, tag: None)), 1)

    def test_an_annotated_tag_gives_its_commit_not_its_own_hash(self):
        listing = f"{'e' * 40}\trefs/tags/v1.2.3\n{HASH}\trefs/tags/v1.2.3^{{}}\n"
        for text, expected in ((listing, HASH), ("", None)):
            done = subprocess.CompletedProcess([], 0, stdout=text)
            with mock.patch.object(checker().subprocess, "run", return_value=done):
                self.assertEqual(checker().tag_commit("a/b", "v1.2.3"), expected)


if __name__ == "__main__":
    unittest.main()
