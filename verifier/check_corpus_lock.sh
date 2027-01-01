#!/usr/bin/env bash
# Copyright 2026 Asqav
# SPDX-License-Identifier: Apache-2.0
#
# Conformance corpus freeze, verification path B (criterion 420)
# Re-derives every manifest.lock.json pin through the sha256sum binary and
# wc, an independent code path from the hashlib pass in
# python/tests/test_corpus_lock.py. CI runs both; any drift exits nonzero
#
# Usage: bash verifier/check_corpus_lock.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCK_NAME="manifest.lock.json"

# SHA-256 of stdin via the system binary (the path-B hash engine)
if command -v sha256sum >/dev/null 2>&1; then
  SHA256_TOOL="sha256sum"
  SHA256_CMD=(sha256sum)
elif command -v shasum >/dev/null 2>&1; then
  SHA256_TOOL="shasum -a 256"
  SHA256_CMD=(shasum -a 256)
else
  echo "FATAL: neither sha256sum nor shasum found; cannot re-derive the corpus pins" >&2
  exit 1
fi

check_lock() {
  local corpus_root="$1"
  local lock="$corpus_root/$LOCK_NAME"

  [[ -f "$lock" ]] || { echo "FATAL: missing lock file: $lock" >&2; exit 1; }

  python3 - "$corpus_root" "$LOCK_NAME" "$SHA256_TOOL" "${SHA256_CMD[@]}" <<'PY'
import json
import os
import subprocess
import sys

root, lock_name, sha_label, *sha_cmd = sys.argv[1:]
lock_path = os.path.join(root, lock_name)
with open(lock_path, encoding="utf-8") as fh:
    lock = json.load(fh)

files = lock["files"]
failures = 0
existing = []
expected = {}
for e in files:
    rel = e["path"]
    full = os.path.join(root, rel)
    if not os.path.isfile(full):
        print(f"DRIFT [{root}] {rel}: pinned file missing", file=sys.stderr)
        failures += 1
        continue
    existing.append(rel)
    expected[rel] = (e["sha256"].lower(), int(e["bytes"]))

if existing:
    # Batch the path-B system binaries (sha256sum/shasum and wc -c) across all files.
    payload = b"".join(p.encode("utf-8") + b"\0" for p in existing)
    sha_out = subprocess.run(
        ["xargs", "-0", *sha_cmd],
        cwd=root,
        input=payload,
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8")
    got_sha = {}
    for line in sha_out.splitlines():
        if not line:
            continue
        digest, rest = line.split(None, 1)
        got_sha[rest.lstrip("*")] = digest.lower()

    wc_out = subprocess.run(
        ["xargs", "-0", "wc", "-c"],
        cwd=root,
        input=payload,
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8")
    got_bytes = {}
    for line in wc_out.splitlines():
        line = line.strip()
        if not line:
            continue
        count, rel = line.split(None, 1)
        if rel in expected:
            got_bytes[rel] = int(count)

    for rel in existing:
        want_sha, want_bytes = expected[rel]
        sha_val = got_sha.get(rel, "")
        if sha_val != want_sha:
            print(f"DRIFT [{root}] {rel}: sha256 {sha_val} != pinned {want_sha}", file=sys.stderr)
            failures += 1
        byte_val = got_bytes.get(rel)
        if byte_val != want_bytes:
            print(f"DRIFT [{root}] {rel}: {byte_val} bytes != pinned {want_bytes}", file=sys.stderr)
            failures += 1

pinned = {e["path"] for e in files}
for dirpath, _dirs, names in os.walk(root):
    for f in names:
        rel = os.path.relpath(os.path.join(dirpath, f), root)
        if f != lock_name and rel not in pinned:
            print(f"DRIFT [{root}] {rel}: on disk but not pinned in the lock", file=sys.stderr)
            failures += 1

body = {k: v for k, v in lock.items() if k != "digest"}
canonical = json.dumps(
    body, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
).encode("utf-8")
got_digest = (
    subprocess.run(sha_cmd, input=canonical, capture_output=True, check=True)
    .stdout.decode("utf-8")
    .split()[0]
    .lower()
)
want_digest = lock["digest"]
if got_digest != want_digest:
    print(f"DRIFT [{root}] manifest digest {got_digest} != pinned {want_digest}", file=sys.stderr)
    failures += 1

if failures > 0:
    print(
        f"FAIL [{root}] {failures} drifted pin(s); regenerate with verifier/freeze_corpus_lock.py",
        file=sys.stderr,
    )
    sys.exit(1)
print(f"ok [{root}] {len(files)} file pins and the manifest digest re-derived via {sha_label}")
PY
}

# Report both corpora before exiting, but any drift reddens the run
status=0
check_lock "$ROOT/conformance" || status=1
check_lock "$ROOT/verifier/conformance-vectors" || status=1
if [[ "$status" -ne 0 ]]; then
  exit "$status"
fi
echo "corpus lock: both corpora match the pins of their current rolling version"
