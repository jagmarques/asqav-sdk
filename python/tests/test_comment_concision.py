"""Fixture tests for the SDK docstring and comment concision checker."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "check_comment_concision.py"
_spec = importlib.util.spec_from_file_location("check_comment_concision", SCRIPT)
assert _spec is not None and _spec.loader is not None
checker = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = checker
_spec.loader.exec_module(checker)

MAX_BLOCK_ROWS = checker.MAX_BLOCK_ROWS
MAX_COMMENT_COLUMNS = checker.MAX_COMMENT_COLUMNS
MAX_DOCSTRING_LINES = checker.MAX_DOCSTRING_LINES
main = checker.main

PKG = checker.SOURCE_DIR


def plant(root: Path, name: str, text: str) -> None:
    target = root / PKG / name
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")


def docstring(lines: int, args: bool = False) -> str:
    """A docstring that spans exactly `lines` physical lines."""
    body = ["    Summary."]
    if args:
        body += ["", "    Args:", "        key: the key."]
    while len(body) < lines - 1:
        body.append("    more")
    body.append('    """')
    return '    """' + "\n".join(body)[4:] + "\n"


def func(name: str, lines: int, args: bool = False) -> str:
    return f"def {name}(key):\n{docstring(lines, args)}    return key\n"


def comment_rows(count: int) -> str:
    return "".join("# row\n" for _ in range(count)) + "x = 1\n"


def run(root: Path, capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main([str(root)])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def test_six_line_docstring_passes(tmp_path, capsys):
    plant(tmp_path, "client.py", func("sign", MAX_DOCSTRING_LINES))
    assert run(tmp_path, capsys)[0] == 0


# NEGCTL: a planted 7-line docstring in client.py through the real main().
def test_seven_line_docstring_in_client_fails(tmp_path, capsys):
    plant(tmp_path, "client.py", func("sign", MAX_DOCSTRING_LINES + 1))
    code, out, _ = run(tmp_path, capsys)
    assert code == 1
    assert "client.py:" in out
    assert "docstring" in out


def test_eighty_one_char_comment_fails(tmp_path, capsys):
    pad = "a" * (MAX_COMMENT_COLUMNS + 1 - len("# "))
    plant(tmp_path, "x.py", f"y = 1\n# {pad}\n")
    code, out, _ = run(tmp_path, capsys)
    assert code == 1
    assert "x.py:2:comment-line" in out


def test_eighty_char_comment_passes(tmp_path, capsys):
    pad = "a" * (MAX_COMMENT_COLUMNS - len("# "))
    plant(tmp_path, "x.py", f"y = 1\n# {pad}\n")
    assert run(tmp_path, capsys)[0] == 0


def test_trailing_comment_counts_its_column(tmp_path, capsys):
    pad = "a" * (MAX_COMMENT_COLUMNS - len("y = 1  # "))
    plant(tmp_path, "x.py", f"y = 1  # {pad}a\n")
    code, out, _ = run(tmp_path, capsys)
    assert code == 1
    assert "x.py:1:comment-line" in out


def test_long_bare_tool_directive_passes(tmp_path, capsys):
    source = REPO / checker.SOURCE_DIR / "extras" / "langchain.py"
    line = next(row for row in source.read_text().splitlines() if "# type:" in row)
    assert len(line) > MAX_COMMENT_COLUMNS
    plant(tmp_path, "x.py", line + "\n    pass\n")
    assert run(tmp_path, capsys)[0] == 0


# NEGCTL: a long prose comment that merely starts with a directive word fails.
@pytest.mark.parametrize("word", ["pragma:", "ruff:", "noqa:"])
def test_directive_prefix_prose_fails(tmp_path, capsys, word):
    plant(tmp_path, "x.py", f"y = 1  # {word} {'a' * MAX_COMMENT_COLUMNS}\n")
    code, out, _ = run(tmp_path, capsys)
    assert code == 1
    assert "x.py:1:comment-line" in out


# NEGCTL: a long prose comment with a directive word in it still fails.
def test_directive_word_inside_prose_still_fails(tmp_path, capsys):
    pad = "a" * MAX_COMMENT_COLUMNS
    plant(tmp_path, "x.py", f"y = 1  # {pad} noqa\n")
    code, out, _ = run(tmp_path, capsys)
    assert code == 1
    assert "x.py:1:comment-line" in out


def test_three_line_comment_block_fails(tmp_path, capsys):
    plant(tmp_path, "x.py", comment_rows(MAX_BLOCK_ROWS + 1))
    code, out, _ = run(tmp_path, capsys)
    assert code == 1
    assert "x.py:1:comment-block" in out


def test_two_line_block_passes(tmp_path, capsys):
    plant(tmp_path, "x.py", comment_rows(MAX_BLOCK_ROWS))
    assert run(tmp_path, capsys)[0] == 0


def test_trailing_comments_do_not_form_a_block(tmp_path, capsys):
    rows = "".join("x = 1  # row\n" for _ in range(MAX_BLOCK_ROWS + 1))
    plant(tmp_path, "x.py", rows)
    assert run(tmp_path, capsys)[0] == 0


def test_public_args_docstring_passes(tmp_path, capsys):
    plant(tmp_path, "client.py", func("sign", MAX_DOCSTRING_LINES + 3, args=True))
    assert run(tmp_path, capsys)[0] == 0


def test_numpy_parameters_docstring_passes(tmp_path, capsys):
    rows = ["Summary.", "", "Parameters", "----------", "key:", "    the key."]
    body = "\n".join(f"    {row}" for row in rows + ["more"] * MAX_DOCSTRING_LINES)
    plant(tmp_path, "client.py", f'def sign(key):\n    """{body[4:]}\n    """\n    return key\n')
    assert run(tmp_path, capsys)[0] == 0


def test_private_args_docstring_fails(tmp_path, capsys):
    plant(tmp_path, "client.py", func("_sign", MAX_DOCSTRING_LINES + 3, args=True))
    code, out, _ = run(tmp_path, capsys)
    assert code == 1
    assert "client.py:2:docstring" in out


def test_private_module_args_docstring_fails(tmp_path, capsys):
    plant(tmp_path, "_helpers.py", func("sign", MAX_DOCSTRING_LINES + 3, args=True))
    assert run(tmp_path, capsys)[0] == 1


def test_method_of_private_class_args_docstring_fails(tmp_path, capsys):
    method = func("sign", MAX_DOCSTRING_LINES + 3, args=True)
    indented = "".join(f"    {line}\n" for line in method.splitlines())
    plant(tmp_path, "client.py", f"class _Signer:\n{indented}")
    assert run(tmp_path, capsys)[0] == 1


def test_method_of_public_class_args_docstring_passes(tmp_path, capsys):
    method = func("sign", MAX_DOCSTRING_LINES + 3, args=True)
    indented = "".join(f"    {line}\n" for line in method.splitlines())
    plant(tmp_path, "client.py", f"class Signer:\n{indented}")
    assert run(tmp_path, capsys)[0] == 0


def test_long_module_docstring_with_args_fails(tmp_path, capsys):
    body = "\n".join(["Summary.", "", "Args:", "    key: the key."] + ["more"] * 5)
    plant(tmp_path, "client.py", f'"""{body}\n"""\n')
    assert run(tmp_path, capsys)[0] == 1


def test_verifier_dir_excluded(tmp_path, capsys):
    plant(tmp_path, "verifier/check.py", func("sign", MAX_DOCSTRING_LINES + 2))
    assert run(tmp_path, capsys)[0] == 0


def test_verifier_prefix_not_excluded(tmp_path, capsys):
    plant(tmp_path, "verifier_extra.py", func("sign", MAX_DOCSTRING_LINES + 2))
    assert run(tmp_path, capsys)[0] == 1


def test_unparsable_file_exits_2(tmp_path, capsys):
    plant(tmp_path, "broken.py", "def (:\n")
    code, _, err = run(tmp_path, capsys)
    assert code == 2
    assert "broken.py" in err


def test_unreadable_file_exits_2(tmp_path, capsys):
    target = tmp_path / PKG / "binary.py"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"\xff\xfe\x00bad")
    code, _, err = run(tmp_path, capsys)
    assert code == 2
    assert "binary.py" in err


def test_missing_source_dir_exits_2(tmp_path, capsys):
    code, _, err = run(tmp_path, capsys)
    assert code == 2
    assert str(PKG.as_posix()) in err


def test_hash_in_string_ignored(tmp_path, capsys):
    pad = "a" * (MAX_COMMENT_COLUMNS + 5)
    rows = "\n".join(f'x{i} = "# {pad}"' for i in range(MAX_BLOCK_ROWS + 1))
    plant(tmp_path, "x.py", rows + "\n")
    assert run(tmp_path, capsys)[0] == 0


# NEGCTL per condition: one planted row each, failing only on its own kind.
@pytest.mark.parametrize(
    ("name", "text", "kind"),
    [
        ("long.py", "# " + "a" * MAX_COMMENT_COLUMNS + "\n", "comment-line"),
        ("block.py", comment_rows(MAX_BLOCK_ROWS + 1), "comment-block"),
        ("client.py", func("_sign", MAX_DOCSTRING_LINES + 3, args=True), "docstring"),
    ],
)
def test_each_condition_fails_only_on_its_own_kind(tmp_path, capsys, name, text, kind):
    plant(tmp_path, name, text)
    code, out, _ = run(tmp_path, capsys)
    assert code == 1
    assert {line.rsplit(":", 1)[1] for line in out.splitlines()} == {kind}


def test_args_docstring_of_a_reexported_name_passes(tmp_path):
    plant(tmp_path, "client/__init__.py", "from ._sign import sign as sign\n")
    plant(tmp_path, "client/_sign.py", func("sign", MAX_DOCSTRING_LINES + 3, args=True))
    assert main([str(tmp_path)]) == 0


def test_args_docstring_of_a_mixin_of_an_exported_class_passes(tmp_path):
    plant(tmp_path, "client/__init__.py", "from ._agent import Agent as Agent\n")
    plant(tmp_path, "client/_agent.py", "class Agent(_Mixin):\n    pass\n")
    rows = func("sign", MAX_DOCSTRING_LINES + 3, args=True).splitlines()
    method = "class _Mixin:\n" + "".join(f"    {row}\n" for row in rows)
    plant(tmp_path, "client/_mixin.py", method)
    assert main([str(tmp_path)]) == 0


def test_negctl_args_docstring_of_an_unexported_private_name_fails(tmp_path):
    plant(tmp_path, "client/__init__.py", "from ._sign import sign as sign\n")
    plant(tmp_path, "client/_sign.py", func("helper", MAX_DOCSTRING_LINES + 3, args=True))
    assert [f.kind for f in checker.scan(tmp_path)] == ["docstring"]


def test_args_docstring_of_an_aliased_reexport_passes(tmp_path):
    plant(tmp_path, "client/__init__.py", "from ._sign import sign as other\n")
    plant(tmp_path, "client/_sign.py", func("sign", MAX_DOCSTRING_LINES + 3, args=True))
    assert main([str(tmp_path)]) == 0


# NEGCTL: the alias name is not the defined name, so a def `sign` stays flagged.
def test_negctl_args_docstring_of_a_def_named_like_an_alias_fails(tmp_path):
    plant(tmp_path, "client/__init__.py", "from ._sign import helper as sign\n")
    plant(tmp_path, "client/_sign.py", func("sign", MAX_DOCSTRING_LINES + 3, args=True))
    assert [f.kind for f in checker.scan(tmp_path)] == ["docstring"]


# NEGCTL: a mixin of a class the package does not export stays flagged.
def test_negctl_args_docstring_of_a_mixin_of_an_unexported_class_fails(tmp_path):
    plant(tmp_path, "client/__init__.py", "from ._agent import Agent as Agent\n")
    agent = "class Agent:\n    pass\n\n\nclass Hidden(_Mixin):\n    pass\n"
    plant(tmp_path, "client/_agent.py", agent)
    rows = func("sign", MAX_DOCSTRING_LINES + 3, args=True).splitlines()
    plant(tmp_path, "client/_mixin.py", "class _Mixin:\n" + "".join(f"    {row}\n" for row in rows))
    assert [f.kind for f in checker.scan(tmp_path)] == ["docstring"]


REPO = SCRIPT.parents[2]
CLIENT_PREFIX = (checker.SOURCE_DIR / "client").as_posix() + "/"
EXTRAS_PREFIX = (checker.SOURCE_DIR / "extras").as_posix() + "/"


@pytest.fixture(scope="module")
def repo_findings():
    return checker.scan(REPO)


def client_findings(root, findings=None):
    rows = checker.scan(root) if findings is None else findings
    return [f for f in rows if f.path.startswith(CLIENT_PREFIX)]


def core_findings(root, findings=None):
    rows = checker.scan(root) if findings is None else findings
    return [f for f in rows if not f.path.startswith(EXTRAS_PREFIX)]


# NEGCTL: a planted 7-line docstring in client/__init__.py is found.
def test_package_filter_finds_a_planted_docstring(tmp_path):
    plant(tmp_path, "client/__init__.py", func("sign", MAX_DOCSTRING_LINES + 1))
    assert client_findings(tmp_path) != []


# NEGCTL: a planted 7-line client docstring is found by the same filter.
def test_client_filter_finds_a_planted_docstring(tmp_path):
    plant(tmp_path, "client/_agent_sign.py", func("sign", MAX_DOCSTRING_LINES + 1))
    assert client_findings(tmp_path) != []


def test_client_py_is_concise(repo_findings):
    assert client_findings(REPO, repo_findings) == []


# NEGCTL: a planted finding in a core module is kept, one in extras/ is not.
def test_core_filter_keeps_core_and_drops_extras(tmp_path):
    plant(tmp_path, "extras/hook.py", func("sign", MAX_DOCSTRING_LINES + 1))
    assert core_findings(tmp_path) == []
    plant(tmp_path, "core.py", func("sign", MAX_DOCSTRING_LINES + 1))
    assert core_findings(tmp_path) != []


def test_core_modules_are_concise(repo_findings):
    assert core_findings(REPO, repo_findings) == []


# NEGCTL: test_seven_line_docstring_in_client_fails runs the same main().
def test_sdk_tree_is_concise(capsys, repo_findings):
    assert repo_findings == []
    assert run(REPO, capsys) == (0, "", "")
