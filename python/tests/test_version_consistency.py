"""Version consistency: asqav __version__ matches the pyproject.toml version,
and the built package names the Python versions it supports.

A mismatch yanked 0.3.7 from PyPI (pyproject.toml shipped a version
different from asqav.__version__).
"""

from __future__ import annotations

import tomllib
from importlib.metadata import metadata
from pathlib import Path

from packaging.specifiers import SpecifierSet

PYPROJECT = Path(__file__).resolve().parent.parent / "pyproject.toml"


def test_dunder_version_matches_pyproject() -> None:
    from asqav import __version__

    with PYPROJECT.open("rb") as fh:
        data = tomllib.load(fh)

    pyproject_version = data["project"]["version"]

    assert __version__ == pyproject_version, (
        f"asqav.__version__ ({__version__!r}) does not match pyproject.toml "
        f"version ({pyproject_version!r}). This is the same drift bug that "
        f"yanked 0.3.7 from PyPI - bump both together."
    )


def test_the_built_package_refuses_python_310_and_takes_311() -> None:
    # pip reads the value that the build wrote, not pyproject.toml
    supported = SpecifierSet(metadata("asqav")["Requires-Python"])

    assert "3.10.19" not in supported, f"Requires-Python {supported} lets pip install on 3.10"
    assert "3.11.0" in supported, f"Requires-Python {supported} shuts out 3.11"
