#!/usr/bin/env python3
"""Run check_build_pins.py [root]: every pip install names exact versions.
Reads workflows and actions. Exit 1 for an unpinned tool or build backend,
2 when nothing was read"""

from __future__ import annotations

import re
import shlex
import subprocess
import sys
import tomllib
from collections.abc import Iterator
from pathlib import Path

import yaml
from check_action_pins import action_files

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = Path("python/pyproject.toml")
WORKFLOWS = Path(".github/workflows")
PINNED = re.compile(r"[\w.-]+(?:\[[\w,.-]+\])?==\d[\w.!+]*")
HASHED_URL = re.compile(r"[\w.-]+(?:\[[\w,.-]+\])? @ https://\S+#sha256=[0-9a-f]{64}(?:&\S+)?")
# Paths in this checkout, or in the checkout an action was fetched as
LOCAL = re.compile(r"(?:\.|\$\{\{ github\.action_path \}\})/[\w./-]+(?:\[.+\])?")
MATRIX = re.compile(r"\$\{\{ matrix\.([\w-]+) \}\}")
PIP = re.compile(r"(?:-m|.*/)?pip[\d.]*")
# A shell inside the line, such as bash -c "pip install x"
NESTED_INSTALL = re.compile(r"(?:\b|-m)pip[\d.]*\s(?:.*\s)?install\b")
OTHER_INSTALLER = re.compile(r"\b(?:pipx|uvx|uv\s+(?:pip|tool|add))\b")
SWITCHES = frozenset({"--no-deps", "--only-binary=:all:"})
PUNCTUATION = "();<>|&`"
OPERATORS = frozenset(PUNCTUATION)
# Bash opens a comment only at a word start, and never inside quotes
COMMENT = re.compile(r"""('[^']*'|"(?:\\.|[^"\\])*"|\\.)|(?<![^\s;&|()<>`])#.*""")


def _commands(line: str) -> Iterator[list[str]]:
    """Split one shell line into its commands, quotes removed."""
    code = COMMENT.sub(lambda match: match[1] or "", line)
    lexer = shlex.shlex(code, posix=True, punctuation_chars=PUNCTUATION)
    lexer.whitespace_split = True
    lexer.commenters = ""
    command: list[str] = []
    for token in lexer:
        if set(token) <= OPERATORS:
            yield command
            command = []
        else:
            command.append(token)
    yield command


def _matrix_values(job: dict, key: str) -> list[str]:
    matrix = (job.get("strategy") or {}).get("matrix") or {}
    rows = [row[key] for row in matrix.get("include", []) if key in row]
    return [str(value) for value in [*matrix.get(key, []), *rows]]


def _unpinned_in_file(root: Path, name: str) -> list[str]:
    text = (root / name).read_text(encoding="utf-8").replace("\\\n", " ")
    lines = [line.split("#")[0].split(" --hash")[0].strip() for line in text.splitlines()]
    return [f"{name}: {line}" for line in lines if line and not PINNED.fullmatch(line)]


def _unpinned_argument(job: dict, argument: str) -> list[str]:
    matrix = MATRIX.fullmatch(argument)
    values = _matrix_values(job, matrix.group(1)) if matrix else [argument]
    forms = (PINNED, HASHED_URL) if matrix else (PINNED, HASHED_URL, LOCAL)
    bad = [value for value in values if not any(form.fullmatch(value) for form in forms)]
    return bad if values else [argument]


def _unpinned_install(root: Path, job: dict, command: list[str], start: int) -> list[str]:
    arguments = command[start:]
    targets = [argument for argument in arguments if not argument.startswith("-")]
    # With no name here pip gets them from stdin or xargs, out of sight
    if not targets:
        return [" ".join(command)]
    # pip itself refuses an unpinned or unhashed name in this mode
    if "--require-hashes" in arguments:
        return []
    # An upgrade cannot move a local path to another version
    local = all(LOCAL.fullmatch(target) for target in targets)
    switches = SWITCHES | ({"-e", "--upgrade"} if local else {"-e"})
    bad: list[str] = []
    rest = iter(arguments)
    for argument in rest:
        if argument == "-r":
            bad += _unpinned_in_file(root, next(rest, ""))
        elif argument not in switches:
            bad += _unpinned_argument(job, argument)
    return bad


def unpinned(root: Path, job: dict, script: str) -> list[str]:
    """The names a run step installs without an exact version."""
    bad: list[str] = []
    for line in script.replace("\\\n", " ").splitlines():
        if OTHER_INSTALLER.search(line):
            bad.append(line.strip())
        if "pip" not in line:
            continue
        for command in _commands(line):
            bad += [word for word in command if NESTED_INSTALL.search(word)]
            at = next((i for i, word in enumerate(command) if PIP.fullmatch(word)), None)
            if at is not None and "install" in command[at:]:
                start = command.index("install", at) + 1
                bad += command[at + 1 : start - 1]
                bad += _unpinned_install(root, job, command, start)
    return bad


def _jobs(root: Path, path: Path) -> dict:
    """A workflow's jobs, or the one run block of an action."""
    document = yaml.safe_load((root / path).read_text(encoding="utf-8"))
    return document["jobs"] if path.parent == WORKFLOWS else {"runs": document["runs"]}


def problems(root: Path) -> list[str]:
    paths = action_files(root)
    if not any(path.parent == WORKFLOWS for path in paths):
        raise FileNotFoundError(f"no workflow under {root}")
    found = [
        f"{path}: {name}: {bad} has no exact version"
        for path in paths
        for name, job in _jobs(root, path).items()
        for step in job.get("steps", [])
        for bad in unpinned(root, job, step.get("run", ""))
    ]
    with (root / PYPROJECT).open("rb") as file:
        backends = tomllib.load(file)["build-system"]["requires"]
    found += [
        f"{PYPROJECT}: build-system: {name} has no exact version"
        for name in backends
        if not PINNED.fullmatch(name)
    ]
    return found


def main(argv: list[str]) -> int:
    try:
        found = problems(Path(argv[0]) if argv else ROOT)
    except (
        OSError,
        ValueError,
        KeyError,
        yaml.YAMLError,
        subprocess.SubprocessError,
    ) as error:
        print(f"check_build_pins: {error}", file=sys.stderr)
        return 2
    print("\n".join(found) or "every install names an exact version")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
