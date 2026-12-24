#!/usr/bin/env python3
"""Fail when a workflow or action file runs an outside action by a movable name.
usage: check_action_pins.py [--tags] [root]
--tags also asks GitHub that each hash is the release its comment names.
exit 1 loose pin, 2 nothing to check or git failure"""

import argparse
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
# A uses key anywhere on a line counts, also in quotes, a flow map or a script
USES = re.compile(r"""(?<![\w.-])["']?uses["']?\s*:(?=\s|$)\s*(.*)""")
# A ? key, an alias key or an escaped key could spell uses unseen
ODD_KEY = re.compile(
    r"""^\s*(?:-\s+)*\?(?:\s|$)|[{,]\s*\?\s|(?:^|[\s{,])\*[^\s,{}\[\]]+\s+:|"[^"]*\\[^"]*"\s*:"""
)
REF = re.compile(r"""(["']?)([^\s"',{}\[\]#&*!|>%@`][^\s"',{}\[\]]*)\1(?=[\s,}\]]|$)""")
COMMIT = re.compile(r"([\w.-]+/[\w.-]+)(?:/[\w./-]+)?@([0-9a-f]{40})")
IMAGE = re.compile(r"docker://[^\s@]+@sha256:[0-9a-f]{64}")
RELEASE = re.compile(r"\s#\s(v\d+\.\d+\.\d+)\s*$")


def judge(value):
    """(ref, problem, pin) of a uses value; a pin is (repo, hash, release)."""
    found = REF.match(value)
    if not found:
        return value.strip() or "(empty)", "is not a plain name on the uses line", None
    ref = found.group(2)
    if ref.startswith("./") and ".." not in ref.split("/"):
        return ref, None, None
    if IMAGE.fullmatch(ref):
        return ref, None, None
    commit = COMMIT.fullmatch(ref)
    if not commit:
        return ref, "is not pinned to a full commit hash", None
    release = RELEASE.search(value)
    if not release:
        return ref, "has no release comment such as # v1.2.3", None
    return ref, None, (*commit.groups(), release.group(1))


def scan(text):
    """(line, ref, problem or None, pin or None) for each uses key of a file."""
    rows = []
    for number, line in enumerate(text.splitlines(), 1):
        if line.lstrip().startswith("#"):
            continue
        if ODD_KEY.search(line):
            rows.append((number, line.strip(), "has a key form that can hide uses", None))
        rest = line
        while found := USES.search(rest):
            rest = found.group(1)
            rows.append((number, *judge(rest)))
    return rows


def action_files(root):
    """Tracked workflow files, and action files in any folder."""
    done = subprocess.run(["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True)
    names = [Path(name) for name in done.stdout.decode().split("\0") if name]
    return sorted(
        name for name in names
        if name.suffix in (".yml", ".yaml")
        and (name.parent == Path(".github/workflows") or name.stem == "action")
    )


def tag_commit(repo, tag):
    """The commit a release tag names on GitHub now, or None without the tag."""
    ref = f"refs/tags/{tag}"
    done = subprocess.run(
        ["git", "ls-remote", f"https://github.com/{repo}", ref, ref + "^{}"],
        capture_output=True, check=True, text=True, timeout=60,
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
            problems.append(f"{repo}@{commit} is not {release}, which is {actual or 'no tag'}")
    return problems


def main(argv=None):
    parser = argparse.ArgumentParser(description="Check that outside actions are pinned.")
    parser.add_argument("--tags", action="store_true", help="also ask GitHub for each release")
    parser.add_argument("root", nargs="?", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    try:
        files = action_files(args.root)
        problems, pins, outside = [], [], 0
        for name in files:
            for number, ref, problem, pin in scan((args.root / name).read_text(encoding="utf-8")):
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
