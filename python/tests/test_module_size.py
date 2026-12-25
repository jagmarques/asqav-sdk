"""Keep the client in small parts: line caps on its modules and functions."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

CLIENT = Path(__file__).resolve().parents[1] / "src" / "asqav" / "client"
MODULE_LINES = 1500  # a module stays under this
FUNCTION_LINES = 150  # a function may reach this


def _modules(root: Path) -> dict[str, str]:
    paths = sorted(root.rglob("*.py"))
    return {str(p.relative_to(root)): p.read_text(encoding="utf-8") for p in paths}


def long_modules(modules: dict[str, str]) -> list[str]:
    return [name for name, text in modules.items() if len(text.splitlines()) >= MODULE_LINES]


def long_functions(modules: dict[str, str]) -> list[str]:
    return [
        f"{name}:{node.name}"
        for name, text in modules.items()
        for node in ast.walk(ast.parse(text))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and (node.end_lineno or node.lineno) - node.lineno + 1 > FUNCTION_LINES
    ]


def test_client_module_under_1500_lines() -> None:
    modules = _modules(CLIENT)
    assert "__init__.py" in modules
    assert long_modules(modules) == []


def test_no_function_over_150_lines() -> None:
    assert long_functions(_modules(CLIENT)) == []


@pytest.mark.parametrize(("lines", "found"), [(1499, []), (1500, ["big.py"])])
def test_negctl_a_module_of_1500_lines_is_found(
    tmp_path: Path, lines: int, found: list[str]
) -> None:
    """NEGCTL: a planted module at the cap."""
    (tmp_path / "big.py").write_text("x = 1\n" * lines, encoding="utf-8")
    assert long_modules(_modules(tmp_path)) == found


@pytest.mark.parametrize("head", ["def f():", "async def f():"])
@pytest.mark.parametrize(("lines", "found"), [(150, []), (151, ["big.py:f"])])
def test_negctl_a_function_of_151_lines_is_found(
    tmp_path: Path, head: str, lines: int, found: list[str]
) -> None:
    """NEGCTL: a planted function one line over the cap."""
    (tmp_path / "big.py").write_text(head + "\n" + "    x = 1\n" * (lines - 1), encoding="utf-8")
    assert long_functions(_modules(tmp_path)) == found
