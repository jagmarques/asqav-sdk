"""Load a tool from tools/ and run its command, shared by the tool tests."""

import contextlib
import importlib
import io
import sys
from pathlib import Path

# The tools import each other by name, as they do when run as scripts
sys.path.append(str(Path(__file__).resolve().parents[1] / "tools"))


def load_tool(name):
    return importlib.import_module(name)


def run(checker, root):
    """(exit code, output) of the command on a folder."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = checker.main([str(root)])
    return code, out.getvalue()
