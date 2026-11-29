import json
import re
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
REWRITE_MAP = REPO_ROOT / "verifier" / "commit-rewrite-map.json"
PRESERVED_TAG = "refs/tags/pre-rewrite/{}"
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")


def restore(run=subprocess.run) -> None:
    mapping = json.loads(REWRITE_MAP.read_text(encoding="utf-8"))["maps"]
    for old in mapping:
        if not COMMIT_RE.fullmatch(old):
            raise ValueError(f"invalid mapped commit: {old!r}")
        run(["git", "fetch", "--no-tags", "origin", old], check=True)
        run(["git", "update-ref", PRESERVED_TAG.format(old), old], check=True)


if __name__ == "__main__":
    restore()
