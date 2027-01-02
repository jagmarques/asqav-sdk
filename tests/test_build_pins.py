"""Install pins: pip installs, uv and Python in CI match the release build."""

import re
import subprocess
import tempfile
import tomllib
import unittest
from pathlib import Path

import yaml
from test_codemap import _repo
from tool_loader import load_tool, run

ROOT = Path(__file__).resolve().parents[1]
RELEASE_TOOLS = "tools/publish-build-requirements.txt"
PINNED_RUN = "pip install pytest==9.0.3"


def checker():
    return load_tool("check_build_pins")


def unpinned(script, job=None):
    return checker().unpinned(ROOT, job or {}, script)


def action_inputs(text, job, action):
    """The inputs of each step of one job that uses the named action."""
    steps = yaml.safe_load(text)["jobs"][job]["steps"]
    used = [step for step in steps if step.get("uses", "").startswith(action + "@")]
    return [step.get("with") or {} for step in used]


def workflow_text(name):
    return (ROOT / ".github/workflows" / name).read_text(encoding="utf-8")


def python_versions(workflow, job):
    inputs = action_inputs(workflow_text(workflow), job, "actions/setup-python")
    return [step["python-version"] for step in inputs]


def uv_versions(ci):
    inputs = action_inputs(ci, "uv-lock-check", "astral-sh/setup-uv")
    return [step.get("version") for step in inputs]


def release_uv():
    text = (ROOT / RELEASE_TOOLS).read_text(encoding="utf-8")
    return re.search(r"^uv==(\S+)", text, re.M)[1]


class ToolVersionTest(unittest.TestCase):
    def test_ci_sets_up_the_uv_the_release_build_pins(self):
        self.assertEqual(uv_versions(workflow_text("ci.yml")), [release_uv()])

    def test_negctl_a_setup_uv_without_a_version_differs(self):
        ci = workflow_text("ci.yml")
        line = f"          version: '{release_uv()}'\n"
        self.assertIn(line, ci)
        self.assertEqual(uv_versions(ci.replace(line, "")), [None])

    def test_the_distribution_job_runs_the_release_python(self):
        built = python_versions("publish.yml", "build-python")
        self.assertEqual(python_versions("publish.yml", "publish-python"), built)
        self.assertEqual(python_versions("ci.yml", "python-distributions"), built)


class RepositoryTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        names = [str(path) for path in load_tool("check_action_pins").action_files(ROOT)]
        names += ["python/pyproject.toml", RELEASE_TOOLS, "tools/wire-vocabulary-requirements.txt"]
        files = {name: (ROOT / name).read_text(encoding="utf-8") for name in names}
        self.root = _repo(Path(folder.name), files)

    def edit(self, name, old, new):
        path = self.root / name
        text = path.read_text(encoding="utf-8")
        self.assertIn(old, text)
        path.write_text(text.replace(old, new), encoding="utf-8")

    def test_every_install_of_this_repository_is_pinned(self):
        self.assertEqual(run(checker(), ROOT), (0, "every install names an exact version\n"))

    def test_negctl_an_unversioned_build_tool_is_named(self):
        self.edit(
            ".github/workflows/ci.yml", 'pip install "pytest==9.0.3"', "pip install pytest"
        )
        self.assertEqual(
            run(checker(), self.root),
            (1, ".github/workflows/ci.yml: actions: pytest has no exact version\n"),
        )

    def test_negctl_a_ranged_install_in_a_composite_action_is_named(self):
        step = """{shell: bash, run: 'pip install "asqav>=0.5.7,<0.6"'}"""
        _repo(self.root, {"x/action.yml": f"runs: {{using: composite, steps: [{step}]}}\n"})
        self.assertEqual(
            run(checker(), self.root),
            (1, "x/action.yml: runs: asqav>=0.5.7,<0.6 has no exact version\n"),
        )

    def test_negctl_a_ranged_build_backend_is_named(self):
        self.edit("python/pyproject.toml", "hatchling==", "hatchling>=")
        code, out = run(checker(), self.root)
        self.assertEqual(code, 1)
        self.assertIn("python/pyproject.toml: build-system: hatchling>=", out)

    def test_nothing_to_read_is_not_a_pass(self):
        (self.root / "python/pyproject.toml").unlink()
        self.assertEqual(run(checker(), self.root)[0], 2)

    def test_a_folder_without_workflows_is_not_a_pass(self):
        remove = ["git", "rm", "-rqf", ".github/workflows"]
        subprocess.run(remove, cwd=self.root, check=True)
        self.assertEqual(run(checker(), self.root)[0], 2)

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
            "true # pip install pytest",
            'pip install --upgrade "${{ github.action_path }}/../python"',
        ):
            with self.subTest(script):
                self.assertEqual(unpinned(script), [])

    def test_negctl_an_install_without_an_exact_version_is_named(self):
        for script, name in (
            ("pip install pytest", "pytest"),
            ("echo a#b && pip install pytest", "pytest"),
            ("python -mpip install pytest", "pytest"),
            ("`pip install pytest`", "pytest"),
            ("xargs pip install < tools.txt", "xargs pip install"),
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
