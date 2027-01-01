#!/usr/bin/env python3
"""Check the files of a PyPI release, then sign, upload and read them back.
usage: pypi_release.py check|upload <folder>; SHA256SUMS holds the build's digests"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from http import HTTPStatus
from pathlib import Path

from cryptography import x509

PROJECT = "asqav"
SBOM = "sbom.cdx.json"
REPOSITORY = "jagmarques/asqav-sdk"
REPOSITORY_URL = f"https://github.com/{REPOSITORY}"
WORKFLOW = "publish.yml"
ENVIRONMENT = "pypi"
PUBLISHER = {
    "kind": "GitHub",
    "repository": REPOSITORY,
    "workflow": WORKFLOW,
    "environment": ENVIRONMENT,
}
TAG = re.compile(r"refs/tags/py-v([0-9][0-9a-z.]*)")
# Sigstore certificate fields: github.com/sigstore/fulcio/blob/main/docs/oid-info.md
CLAIM = "1.3.6.1.4.1.57264.1."
PYPI = "https://pypi.org"
READ_TRIES = 20
READ_PAUSE_S = 15
TIMEOUT_S = 30


def release_version(ref: str) -> str:
    match = TAG.fullmatch(ref)
    if not match:
        raise SystemExit(f"{ref} is no tag of a Python release")
    return match[1]


def release_files(folder: Path, sums: str, version: str) -> dict[Path, str]:
    """The sdist and the wheel with their digests, when the folder is the build's."""
    stem = f"dist/{PROJECT}-{version}"
    names = {f"{stem}.tar.gz", f"{stem}-py3-none-any.whl"}
    built = {name: digest for digest, name in (line.split() for line in sums.splitlines())}
    if set(built) != names | {SBOM}:
        raise SystemExit(f"the build of {version} names other files: {sorted(built)}")
    found = {
        path.relative_to(folder).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in folder.rglob("*")
        if not path.is_dir()
    }
    if found != built:
        wrong = sorted(name for name, _ in found.items() ^ built.items())
        raise SystemExit(f"not the files of the build: {sorted(set(wrong))}")
    return {folder / name: built[name] for name in sorted(names)}


def attestation_of(path: Path) -> Path:
    return path.with_name(f"{path.name}.publish.attestation")


def _der(text: str) -> bytes:
    """A short UTF8String, the form of every claim below."""
    raw = text.encode()
    return bytes([0x0C, len(raw)]) + raw


def check_claims(attestation: dict, ref: str, commit: str) -> None:
    """Stop unless the signer is this run: repository, workflow, tag, environment."""
    expected = {
        "issuer": ("8", "https://token.actions.githubusercontent.com"),
        "repository": ("12", REPOSITORY_URL),
        "commit": ("13", commit),
        "ref": ("14", ref),
        "workflow": ("18", f"{REPOSITORY_URL}/.github/workflows/{WORKFLOW}@{ref}"),
        "environment": ("23", ENVIRONMENT),
    }
    der = base64.b64decode(attestation["verification_material"]["certificate"])
    held = {
        extension.oid.dotted_string: extension.value.value
        for extension in x509.load_der_x509_certificate(der).extensions
        if extension.oid.dotted_string.startswith(CLAIM)
    }
    wrong = [name for name, (oid, text) in expected.items() if held.get(CLAIM + oid) != _der(text)]
    if wrong:
        raise SystemExit(f"the attestation was signed with another {', '.join(wrong)}")


def sign(files: list[Path], ref: str, commit: str) -> list[Path]:
    """One verified attestation next to each file."""
    subprocess.run(["pypi-attestations", "sign", *files], check=True)
    attestations = [attestation_of(path) for path in files]
    present = sorted(files[0].parent.iterdir())
    if present != sorted([*files, *attestations]):
        raise SystemExit(f"not one attestation per file: {[path.name for path in present]}")
    identity = f"{REPOSITORY_URL}/.github/workflows/{WORKFLOW}@{ref}"
    verify = ["pypi-attestations", "verify", "attestation", "--identity", identity]
    subprocess.run([*verify, *files], check=True)
    for path in attestations:
        check_claims(json.loads(path.read_text(encoding="utf-8")), ref, commit)
    return attestations


def publish(files: list[Path], attestations: list[Path]) -> None:
    # uv sends only the attestations it is given, and takes keys from UV_ names
    env = {name: value for name, value in os.environ.items() if not name.startswith("UV_")}
    command = ["uv", "publish", "--no-config", "--trusted-publishing", "always"]
    subprocess.run([*command, *files, *attestations], env=env, check=True)


def load(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=TIMEOUT_S) as response:
        return json.load(response)


def fetch(url: str, files: int = 0) -> dict:
    """The JSON at the address, once PyPI shows it with that many files."""
    for left in reversed(range(READ_TRIES)):
        try:
            page = load(url)
            if not left or len(page.get("urls", [])) >= files:
                return page
            print(f"{url}: a file is missing, {left} tries left", file=sys.stderr)
        except urllib.error.URLError as error:
            print(f"{url}: {error}, {left} tries left", file=sys.stderr)
            if not left:
                raise SystemExit(f"{url} can not be read") from error
        time.sleep(READ_PAUSE_S)
    raise AssertionError("READ_TRIES is not positive")


def release_url(version: str) -> str:
    return f"{PYPI}/pypi/{PROJECT}/{version}/json"


def digests(release: dict) -> dict[str, str]:
    return {entry["filename"]: entry["digests"]["sha256"] for entry in release["urls"]}


def held_files(version: str) -> dict[str, str]:
    """What PyPI holds of this version before the upload, nothing on a 404."""
    try:
        return digests(load(release_url(version)))
    except urllib.error.HTTPError as error:
        if error.code != HTTPStatus.NOT_FOUND:
            raise
        return {}


def check_provenance(path: Path, provenance: dict, ref: str, commit: str) -> None:
    """Stop unless PyPI shows a provenance of this run for exactly this file."""
    bundles = provenance["attestation_bundles"]
    if not bundles or not all(bundle["attestations"] for bundle in bundles):
        raise SystemExit(f"PyPI holds no attestation for {path.name}")
    for bundle in bundles:
        publisher = {name: bundle["publisher"].get(name) for name in PUBLISHER}
        if publisher != PUBLISHER:
            raise SystemExit(f"PyPI names another publisher for {path.name}: {publisher}")
        for attestation in bundle["attestations"]:
            check_claims(attestation, ref, commit)
    with tempfile.TemporaryDirectory() as folder:
        saved = Path(folder) / "provenance.json"
        saved.write_text(json.dumps(provenance), encoding="utf-8")
        verify = ["pypi-attestations", "verify", "pypi", "--repository", REPOSITORY_URL]
        subprocess.run([*verify, "--provenance-file", saved, path], check=True)


def check_held(files: dict[Path, str], version: str, ref: str, commit: str) -> None:
    """Let a rerun finish its own release, and never mix two builds in one."""
    held = held_files(version)
    if not held.items() <= {path.name: digest for path, digest in files.items()}.items():
        raise SystemExit(f"PyPI holds files of another build of {version}: {held}")
    check_shown([path for path in files if path.name in held], version, ref, commit)


def read_back(files: dict[Path, str], version: str, ref: str, commit: str) -> None:
    shown = digests(fetch(release_url(version), len(files)))
    if shown != {path.name: digest for path, digest in files.items()}:
        raise SystemExit(f"PyPI shows other files for {version}: {shown}")
    check_shown(list(files), version, ref, commit)


def check_shown(files: list[Path], version: str, ref: str, commit: str) -> None:
    for path in files:
        provenance = fetch(f"{PYPI}/integrity/{PROJECT}/{version}/{path.name}/provenance")
        check_provenance(path, provenance, ref, commit)
        print(f"{path.name} is on PyPI with the provenance of this run")


def main(argv: list[str]) -> None:
    if len(argv) != 2 or argv[0] not in ("check", "upload"):
        raise SystemExit(__doc__)
    ref, commit = os.environ["GITHUB_REF"], os.environ["GITHUB_SHA"]
    version = release_version(ref)
    files = release_files(Path(argv[1]), os.environ["SHA256SUMS"], version)
    if argv[0] == "upload":
        check_held(files, version, ref, commit)
        # PyPI answers 200 to a file it holds with the same digest
        publish(list(files), sign(list(files), ref, commit))
        read_back(files, version, ref, commit)


if __name__ == "__main__":
    main(sys.argv[1:])
