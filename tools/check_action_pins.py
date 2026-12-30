#!/usr/bin/env python3
"""Run check_action_pins.py [--tags] [root]. Use --tags to verify release tags.
Exit 1 for pin or YAML errors, 2 for no files or Git or I/O errors"""

import argparse
from pathlib import Path
import re
import subprocess
import sys

import yaml
from yaml.nodes import MappingNode, ScalarNode, SequenceNode

ROOT = Path(__file__).resolve().parents[1]
COMMIT = re.compile(r"([\w.-]+/[\w.-]+)(?:/[\w./-]+)?@([0-9a-f]{40})")
IMAGE = re.compile(r"docker://[^\s@]+@sha256:[0-9a-f]{64}")
RELEASE = re.compile(r"\s#\s(v\d+\.\d+\.\d+)\s*$")


def judge(value, text):
    """Return the reference, problem and optional release pin."""
    if (
        not isinstance(value, ScalarNode)
        or value.start_mark.line != value.end_mark.line
    ):
        return "(uses)", "is not a single-line name", None
    ref = value.value
    if not ref or any(c.isspace() for c in ref):
        return "(uses)", "is not a plain action name", None
    if ref.startswith("./") and ".." not in ref.split("/"):
        return ref, None, None
    if IMAGE.fullmatch(ref):
        return ref, None, None
    commit = COMMIT.fullmatch(ref)
    if not commit:
        return ref, "is not pinned to a full commit hash", None
    start = value.end_mark.index
    end = text.find("\n", start)
    release = RELEASE.search(text[start : end if end >= 0 else len(text)])
    if not release:
        return ref, "has no release comment such as # v1.2.3", None
    return ref, None, (*commit.groups(), release.group(1))


def uses_entries(document):
    """Visit job and step references once, keeping duplicate mapping entries."""
    seen = set()

    def entries(node, name):
        marker = (id(node), name)
        if not isinstance(node, MappingNode) or marker in seen:
            return
        seen.add(marker)
        for key, value in node.value:
            # A merge key can bring in a step or its uses
            if key.tag == "tag:yaml.org,2002:merge":
                many = isinstance(value, SequenceNode)
                for merged in value.value if many else [value]:
                    yield from entries(merged, name)
                continue
            if name is None or isinstance(key, ScalarNode) and key.value == name:
                yield key, value

    def steps(parent):
        for _, sequence in entries(parent, "steps"):
            if isinstance(sequence, SequenceNode):
                for step in sequence.value:
                    yield from entries(step, "uses")

    for _, jobs in entries(document, "jobs"):
        for _, job in entries(jobs, None):
            yield from entries(job, "uses")
            yield from steps(job)
    for _, runs in entries(document, "runs"):
        # The runner reads this word in any letter case
        if any(isinstance(v, ScalarNode) and v.value.lower() == "composite"
               for _, v in entries(runs, "using")):
            yield from steps(runs)


def scan(text):
    """Read YAML nodes so duplicate keys stay visible."""
    rows = []
    try:
        for document in yaml.compose_all(text, Loader=yaml.SafeLoader):
            for key, value in uses_entries(document):
                rows.append((key.start_mark.line + 1, *judge(value, text)))
    except (yaml.YAMLError, RecursionError) as error:
        mark = getattr(error, "problem_mark", None)
        return [(mark.line + 1 if mark else 1, "(document)", "invalid YAML", None)]
    return sorted(rows, key=lambda row: row[0])


def action_files(root):
    """Tracked workflow files, and action files in any folder."""
    done = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True
    )
    names = [Path(name) for name in done.stdout.decode().split("\0") if name]
    return sorted(
        name
        for name in names
        if name.suffix in (".yml", ".yaml")
        and (name.parent == Path(".github/workflows") or name.stem == "action")
    )


def tag_commit(repo, tag):
    """The commit a release tag names on GitHub now, or None without the tag."""
    ref = f"refs/tags/{tag}"
    done = subprocess.run(
        ["git", "ls-remote", f"https://github.com/{repo}", ref, ref + "^{}"],
        capture_output=True,
        check=True,
        text=True,
        timeout=60,
    )
    # An annotated tag lists its own hash first, then the commit it points to
    hashes = [line.split("\t")[0] for line in done.stdout.splitlines()]
    return hashes[-1] if hashes else None


def moved(pins, lookup=tag_commit):
    """One line for each pin whose hash is not the release in its comment."""
    problems = []
    for repo, commit, release in sorted(set(pins)):
        actual = lookup(repo, release)
        if actual != commit:
            problems.append(
                f"{repo}@{commit} is not {release}, which is {actual or 'no tag'}"
            )
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Check that outside actions are pinned."
    )
    parser.add_argument(
        "--tags", action="store_true", help="also ask GitHub for each release"
    )
    parser.add_argument("root", nargs="?", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    try:
        files = action_files(args.root)
        problems, pins, outside = [], [], 0
        for name in files:
            for number, ref, problem, pin in scan(
                (args.root / name).read_text(encoding="utf-8")
            ):
                outside += bool(problem) or not ref.startswith("./")
                if problem:
                    problems.append(f"{name}:{number}: {ref} {problem}")
                if pin:
                    pins.append(pin)
        loose = len(problems)
        if args.tags:
            problems += moved(pins)
    except (OSError, UnicodeDecodeError, subprocess.SubprocessError) as error:
        print(f"check_action_pins: {error}", file=sys.stderr)
        return 2
    if not files:
        print("check_action_pins: no workflow or action file found", file=sys.stderr)
        return 2
    for problem in problems:
        print(problem, file=sys.stderr)
    pinned = f"{outside - loose} of {outside} outside actions pinned"
    print(f"check_action_pins: {pinned}, {len(files)} files")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
