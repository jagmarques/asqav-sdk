"""Install pins: CI and the release build name one exact version of each tool."""

import contextlib
import importlib.util
import io
import shutil
import tempfile
import tomllib
import unittest
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RELEASE_TOOLS = "tools/publish-build-requirements.txt"
PINNED_RUN = "pip install pytest==9.0.3"


@cache
def checker():
    spec = importlib.util.spec_from_file_location("build_pins", ROOT / "tools/check_build_pins.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(root):
    """(exit code, output) of the command on a folder."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        code = checker().main([str(root)])
    return code, out.getvalue()


def unpinned(script, job=None):
    return checker().unpinned(ROOT, job or {}, script)


class RepositoryTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        shutil.copytree(ROOT / ".github/workflows", self.root / ".github/workflows")
        for name in ("python/pyproject.toml", RELEASE_TOOLS, "tools/wire-vocabulary-requirements.txt"):
            (self.root / name).parent.mkdir(exist_ok=True)
            shutil.copy(ROOT / name, self.root / name)

    def edit(self, name, old, new):
        path = self.root / name
        text = path.read_text(encoding="utf-8")
        self.assertIn(old, text)
        path.write_text(text.replace(old, new), encoding="utf-8")

    def test_every_install_of_this_repository_is_pinned(self):
        self.assertEqual(run(ROOT), (0, "every install names an exact version\n"))

    def test_negctl_an_unversioned_build_tool_is_named(self):
        self.edit(
            ".github/workflows/ci.yml", 'pip install "pytest==9.0.3"', "pip install pytest"
        )
        self.assertEqual(
            run(self.root),
            (1, ".github/workflows/ci.yml: actions: pytest has no exact version\n"),
        )

    def test_negctl_a_ranged_build_backend_is_named(self):
        self.edit("python/pyproject.toml", "hatchling==", "hatchling>=")
        code, out = run(self.root)
        self.assertEqual(code, 1)
        self.assertIn("python/pyproject.toml: build-system: hatchling>=", out)

    def test_nothing_to_read_is_not_a_pass(self):
        (self.root / "python/pyproject.toml").unlink()
        self.assertEqual(run(self.root)[0], 2)

    def test_a_folder_without_workflows_is_not_a_pass(self):
        shutil.rmtree(self.root / ".github/workflows")
        (self.root / ".github/workflows").mkdir()
        self.assertEqual(run(self.root)[0], 2)

    def test_the_backend_is_the_one_the_release_build_installs(self):
        with (ROOT / "python/pyproject.toml").open("rb") as file:
            (backend,) = tomllib.load(file)["build-system"]["requires"]
        lines = (ROOT / RELEASE_TOOLS).read_text(encoding="utf-8").splitlines()
        self.assertIn(f"{backend} \\", lines)


class InstallLineTest(unittest.TestCase):
    def test_exact_installs_pass(self):
        for script in (
            PINNED_RUN,
            'python -m pip install "moto[s3]==5.1.0" && pytest',
            'pip install -e "./python[all,dev]"',
            "pip install --require-hashes -r made-in-this-job.txt",
            "pip install -r tools/wire-vocabulary-requirements.txt",
            'pip install "a[b] @ https://example.com/a.tar.gz#sha256=' + "0" * 64 + '"',
            "pip uninstall -y pytest",
            "# pip install pytest",
        ):
            with self.subTest(script):
                self.assertEqual(unpinned(script), [])

    def test_negctl_an_install_without_an_exact_version_is_named(self):
        for script, name in (
            ("pip install pytest", "pytest"),
            ("python3 -m pip install --no-deps pytest", "pytest"),
            ("pip install \\\n  pytest", "pytest"),
            ("cd python && pip3.12 install pytest>8", "pytest"),
            ("pip install pytest==9.*", "pytest==9.*"),
            ("pip install pytest~=9.0", "pytest~=9.0"),
            ("pip install --upgrade pytest==9.0.3", "--upgrade"),
            ("pip install --require-hashes-not pytest==9.0.3", "--require-hashes-not"),
            ("uv pip install pytest", "uv pip install pytest"),
            ("pipx install build", "pipx install build"),
            ("bash -c 'pip install pytest'", "pip install pytest"),
            ("pip install a@https://example.com/a.tar.gz", "a@https://example.com/a.tar.gz"),
        ):
            with self.subTest(script):
                self.assertIn(name, unpinned(script))

    def test_negctl_a_matrix_value_is_judged(self):
        def job(floor):
            return {"strategy": {"matrix": {"include": [{"floor": "dspy==2.6.0"}, {"floor": floor}]}}}

        script = 'pip install "${{ matrix.floor }}"'
        self.assertEqual(unpinned(script, job("crewai==0.95.0")), [])
        self.assertEqual(unpinned(script, job("crewai>=0.95.0")), ["crewai>=0.95.0"])
        self.assertEqual(unpinned(script), ["${{ matrix.floor }}"])

    def test_negctl_a_requirements_file_with_a_range_is_named(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "tools.txt").write_text("build==1.6.1\npytest>=8\n", encoding="utf-8")
            found = checker().unpinned(Path(folder), {}, "pip install -r tools.txt")
        self.assertEqual(found, ["tools.txt: pytest>=8"])


if __name__ == "__main__":
    unittest.main()
