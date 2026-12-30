"""Version consistency: asqav __version__ matches the pyproject.toml version.

A mismatch yanked 0.3.7 from PyPI (pyproject.toml shipped a version
different from asqav.__version__).
"""

from __future__ import annotations

import tomllib
from pathlib import Path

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
