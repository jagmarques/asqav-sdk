#!/usr/bin/env python3
"""Run check_build_pins.py [root]: every pip install names exact versions.
Exit 1 for an unpinned tool or build backend, 2 when nothing was read"""

from __future__ import annotations

import re
import shlex
import sys
import tomllib
from collections.abc import Iterator
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
PYPROJECT = Path("python/pyproject.toml")
PINNED = re.compile(r"[\w.-]+(?:\[[\w,.-]+\])?==\d[\w.!+]*")
HASHED_URL = re.compile(r"[\w.-]+(?:\[[\w,.-]+\])? @ https://\S+#sha256=[0-9a-f]{64}(?:&\S+)?")
LOCAL = re.compile(r"\./[\w./-]+(?:\[.+\])?")
MATRIX = re.compile(r"\$\{\{ matrix\.([\w-]+) \}\}")
PIP = re.compile(r"(?:.*/)?pip[\d.]*")
# A shell inside the line, such as bash -c "pip install x"
NESTED_INSTALL = re.compile(r"\bpip[\d.]*\s(?:.*\s)?install\b")
OTHER_INSTALLER = re.compile(r"\b(?:pipx|uvx|uv\s+(?:pip|tool|add))\b")
SWITCHES = frozenset({"--no-deps", "--only-binary=:all:"})
OPERATORS = frozenset("();<>|&")


def _commands(line: str) -> Iterator[list[str]]:
    """Split one shell line into its commands, quotes removed."""
    lexer = shlex.shlex(line, posix=True, punctuation_chars=True)
    lexer.whitespace_split = True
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


def _unpinned_install(root: Path, job: dict, arguments: list[str]) -> list[str]:
    # pip itself refuses an unpinned or unhashed name in this mode
    if "--require-hashes" in arguments:
        return []
    bad: list[str] = []
    rest = iter(arguments)
    for argument in rest:
        if argument == "-r":
            bad += _unpinned_in_file(root, next(rest, ""))
        elif argument != "-e" and argument not in SWITCHES:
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
                bad += _unpinned_install(root, job, command[start:])
    return bad


def problems(root: Path) -> list[str]:
    folder = root / ".github/workflows"
    paths = sorted(path for path in folder.iterdir() if path.suffix in (".yml", ".yaml"))
    if not paths:
        raise FileNotFoundError(f"no workflow under {root}")
    found = [
        f"{path.relative_to(root)}: {name}: {bad} has no exact version"
        for path in paths
        for name, job in yaml.safe_load(path.read_text(encoding="utf-8"))["jobs"].items()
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
    except (OSError, ValueError, KeyError, yaml.YAMLError) as error:
        print(f"check_build_pins: {error}", file=sys.stderr)
        return 2
    print("\n".join(found) or "every install names an exact version")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
