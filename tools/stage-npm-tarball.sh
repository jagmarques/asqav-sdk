#!/usr/bin/env bash
# Stage one packed tarball on npm and compare the staged file with its sha256
# usage: stage-npm-tarball.sh <tarball> <sha256>; a maintainer approves the stage
set -euo pipefail

tarball=$1
expected=$2
# The job's identity token signs the attestation; npm would log in with it
unset ACTIONS_ID_TOKEN_REQUEST_URL ACTIONS_ID_TOKEN_REQUEST_TOKEN

digest() { openssl dgst -sha256 -r "$1" | cut -d ' ' -f 1; }
refuse() {
  echo "$1" >&2
  exit 1
}

[ "$(digest "$tarball")" = "$expected" ] || refuse "$tarball is not the attested tarball"

output=$(npm stage publish "$tarball" --access public)
echo "$output"
stage=$(sed -nE 's/^\+ .* \(staged with id ([0-9a-f-]{36})\)$/\1/p' <<<"$output")
[ -n "$stage" ] || refuse "npm names no stage id, so the staged file is unchecked"

copy=$(mktemp -d)
(cd "$copy" && npm stage download "$stage") ||
  refuse "Stage $stage can not be read back: reject it"
[ "$(digest "$copy"/*-"$stage.tgz")" = "$expected" ] ||
  refuse "Stage $stage holds other bytes: reject it"
echo "Stage $stage holds sha256 $expected and waits for a maintainer's approval"
