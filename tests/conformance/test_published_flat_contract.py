"""The published artifacts carry every flat hash-mode signed member."""
from __future__ import annotations

import json
import sys
import tarfile
import zipfile
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "verifier" / "artifact_probe"))

import probe_published_artifacts as probe

REQUIRED, OPTIONAL = probe.load_contract()
ALL = REQUIRED + OPTIONAL

def _wheel(tmp_path, names) -> Path:
    with zipfile.ZipFile(tmp_path / "asqav.whl", "w") as wheel:
        wheel.writestr(probe.WHEEL_MEMBER, "FIELDS = " + json.dumps(list(names)))
    return tmp_path / "asqav.whl"

def _tgz(tmp_path, names) -> Path:
    source = tmp_path / probe.TS_MEMBER
    source.write_text("FIELDS = " + json.dumps(list(names)))
    with tarfile.open(tmp_path / "asqav.tgz", "w:gz") as tar:
        tar.add(source, "package/dist/" + probe.TS_MEMBER)
    return tmp_path / "asqav.tgz"

def test_conforming_artifacts_pass(tmp_path):
    assert probe.probe_flat_contract(_wheel(tmp_path, ALL), _tgz(tmp_path, ALL)) == []

# NEGCTL: the 0.10.14 wheel quotes every flat name but previous_receipt_hash.
def test_negctl_wheel_0_10_14_shape(tmp_path):
    got = probe.probe_flat_contract(_wheel(tmp_path, REQUIRED[:-1]), _tgz(tmp_path, ALL))
    assert got == [f"wheel: missing {name}" for name in (REQUIRED[-1],) + OPTIONAL]

def test_contract_matches_vector():
    shipped = json.loads((_ROOT / "contracts" / "flat-signed.json").read_text())
    assert ([*REQUIRED], [*OPTIONAL]) == (shipped["required"], shipped["optional"])
    assert (len(REQUIRED), len(OPTIONAL)) == (12, 3)

def test_negctl_tarball_drops_optional(tmp_path):
    wheel = _wheel(tmp_path, ALL)
    got = probe.probe_flat_contract(wheel, _tgz(tmp_path, REQUIRED + OPTIONAL[1:]))
    assert got == [f"tarball: missing {OPTIONAL[0]}"]

def test_negctl_no_ts_member(tmp_path):
    empty = tmp_path / "empty.tgz"
    tarfile.open(empty, "w:gz").close()
    got = probe.probe_flat_contract(_wheel(tmp_path, ALL), empty)
    assert got == [f"tarball: no {probe.TS_MEMBER}"]

def test_main_exit_code(tmp_path):
    tgz = _tgz(tmp_path, ALL)
    assert probe.main(["--wheel", str(_wheel(tmp_path, ALL)), "--tarball", str(tgz)]) == 0
    short = str(_wheel(tmp_path, REQUIRED[:-1]))
    assert probe.main(["--wheel", short, "--tarball", str(tgz)]) == 1

def test_probe_never_extracts(tmp_path):
    with tarfile.open(tmp_path / "evil.tgz", "w:gz") as tar:
        tar.addfile(tarfile.TarInfo("../evil.js"))
        link = tarfile.TarInfo("package/dist/" + probe.TS_MEMBER)
        link.type, link.linkname = tarfile.SYMTYPE, "../../../evil.js"
        tar.addfile(link)
    got = probe.probe_flat_contract(_wheel(tmp_path, ALL), tmp_path / "evil.tgz")
    assert got == [f"tarball: no {probe.TS_MEMBER}"]
    assert not (tmp_path.parent / "evil.js").exists()
