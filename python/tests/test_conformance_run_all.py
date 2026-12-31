# Copyright 2026 Asqav
# SPDX-License-Identifier: Apache-2.0
"""Receipt kinds against offline verifiers, tools/conformance_run_all.py."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from asqav.client._sign_checks import (
    _CODE_AUTHORSHIP_RECEIPT_TYPE,
    _RISK_ACCEPTANCE_RECEIPT_TYPE,
)
from asqav.verifier.oracle import core
from asqav.verifier.oracle.adapters import aerf

_ROOT = Path(__file__).resolve().parents[2]
_TOOL = _ROOT / "tools" / "conformance_run_all.py"
_DOCS = _ROOT / "docs" / "offline-verification.md"
_CORPUS = _ROOT / "verifier" / "conformance-vectors"

FOREIGN = ("acta", "aerf", "agentreceipts", "authproof", "pipelock-evidence-v2", "w3c-vc")
RULING = "protectmcp:lifecycle:oversight_ruling"
VERIFIER_NAMES = ("python-standalone", "python-oracle", "typescript")
KIND_NAMES = (
    "protectmcp:acknowledgment",
    "protectmcp:decision",
    "protectmcp:restraint",
    "protectmcp:lifecycle",
    "protectmcp:lifecycle:configuration_change",
    _RISK_ACCEPTANCE_RECEIPT_TYPE,
    RULING,
    _CODE_AUTHORSHIP_RECEIPT_TYPE,
    "protectmcp:observation",
    "protectmcp:observation:result_bound",
    "asqav ML-DSA-65",
    "asqav flat hash mode",
    *FOREIGN,
)
#: Open gaps. A test below holds each one, so a closed one must leave this list
KNOWN_GAPS = (
    (RULING, "python-standalone"),
    (RULING, "python-oracle"),
    (RULING, "typescript"),
    ("asqav flat hash mode", "python-standalone"),
    ("acta", "python-standalone"),
    ("aerf", "python-standalone"),
    ("agentreceipts", "python-standalone"),
    ("authproof", "python-standalone"),
    ("pipelock-evidence-v2", "python-standalone"),
    ("w3c-vc", "python-standalone"),
)
CELLS = [(kind, verifier) for kind in KIND_NAMES for verifier in VERIFIER_NAMES]


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def refuse(*_args, **_kwargs):
        raise AssertionError("network call to a live service refused")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def _load():
    assert _TOOL.is_file(), "tools/conformance_run_all.py does not exist"
    spec = importlib.util.spec_from_file_location("conformance_run_all", _TOOL)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    pytest.importorskip("cryptography")
    pytest.importorskip("dilithium_py")
    return module


def _need(tool, verifier: str) -> None:
    if verifier == "typescript" and not tool.TS_DIST.exists():
        pytest.skip("typescript/dist is not built in this environment")


def _only(tool, monkeypatch, **verifiers) -> None:
    monkeypatch.setattr(tool, "VERIFIERS", verifiers)
    monkeypatch.setattr(tool, "missing_tools", lambda: [])


def _answer(kind: str, verifier: str) -> list[str]:
    tool = _load()
    _need(tool, verifier)
    one = tool.load_kinds(kind)[0]
    return tool.VERIFIERS[verifier]([json.dumps(one.receipt)], one.keys)


def test_every_registered_type_and_corpus_format_is_a_kind() -> None:
    tool = _load()
    assert [k.name for k in tool.load_kinds("all")] == list(KIND_NAMES)
    formats = {e["format"] for e in json.loads((_CORPUS / "manifest.json").read_text())}
    assert formats == {"asqav-native", *FOREIGN}


@pytest.mark.parametrize(("kind", "verifier"), [c for c in CELLS if c not in KNOWN_GAPS])
def test_verifier_accepts_a_genuine_receipt_of_the_kind(kind, verifier) -> None:
    # The single-file verifier withholds "verified" until a time anchor holds
    want = "unanchored" if verifier == "python-standalone" else "verified"
    assert _answer(kind, verifier) == [want]


@pytest.mark.parametrize(("kind", "verifier"), KNOWN_GAPS)
def test_a_known_gap_is_still_open(kind, verifier) -> None:
    """Red when the gap is closed, and red when it turns into a crash."""
    assert (kind, verifier) in CELLS
    assert _answer(kind, verifier) in (["unverified"], ["unchecked"], ["no-key"])


def test_without_cryptography_the_tool_says_not_measured() -> None:
    code = (
        "import runpy, sys; sys.modules['cryptography'] = None; "
        f"sys.argv = ['run_all']; runpy.run_path({str(_TOOL)!r}, run_name='__main__')"
    )
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert (run.returncode, "Traceback" in run.stderr) == (2, False), run.stderr[-400:]
    assert "not measured, missing: pip install cryptography" in run.stderr


@pytest.mark.parametrize("verifier", VERIFIER_NAMES)
def test_no_changed_record_is_accepted(monkeypatch, verifier) -> None:
    tool = _load()
    _need(tool, verifier)
    _only(tool, monkeypatch, **{verifier: tool.VERIFIERS[verifier]})
    kinds = tool.load_kinds("all")
    assert tool.run(kinds, 40 * len(kinds), seed=7) == []
    able = [k for k in kinds if (k.name, verifier) not in KNOWN_GAPS]
    assert [k.checked for k in able] == [{verifier: 40}] * len(able)


def test_negctl_a_verifier_that_skips_the_signature_is_caught(monkeypatch, capsys) -> None:
    # NEGCTL: the planted bad input must be refused by the code other tests use
    tool = _load()
    _only(tool, monkeypatch, blind=lambda texts, keys: ["verified"] * len(texts))
    assert tool.main(["--mutations", "91", "--json"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert (result["changed_records_checked"], result["changed_records_accepted"]) == (91, 91)
    assert result["gaps"] == []


def test_negctl_mint_reads_the_standalone_genesis_seed(monkeypatch) -> None:
    tool = _load()
    payload = tool.mint(RULING).receipt["payload"]
    assert payload["previousReceiptHash"] == tool.standalone.FIRST_RECEIPT_SEED
    changed = payload["payload_digest"]["hash"]
    assert changed != payload["previousReceiptHash"]
    monkeypatch.setattr(tool.standalone, "FIRST_RECEIPT_SEED", changed)
    assert tool.mint(RULING).receipt["payload"]["previousReceiptHash"] == changed


def test_negctl_minting_leaves_no_bytecode_in_the_corpus_folder(monkeypatch, tmp_path) -> None:
    # NEGCTL: bytecode is on, and a copy stands in for the corpus folder
    tool = _load()
    name = "gen_article_50_vectors"
    shutil.copy(_CORPUS / f"{name}.py", tmp_path)
    monkeypatch.syspath_prepend(tmp_path)
    # Set before the delete, so that the undo also drops the copy
    monkeypatch.setitem(sys.modules, name, None)
    del sys.modules[name]
    monkeypatch.setattr(sys, "pycache_prefix", None)
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    tool.mint(RULING)
    assert Path(sys.modules[name].__file__).parent == tmp_path
    assert not (tmp_path / "__pycache__").exists(), "minting wrote bytecode beside the corpus"
    assert sys.dont_write_bytecode is False, "minting did not restore the flag"


def test_control_a_verifier_that_refuses_everything_is_a_gap_not_a_pass(monkeypatch, capsys) -> None:
    tool = _load()
    _only(tool, monkeypatch, wall=lambda texts, keys: ["unverified"] * len(texts))
    assert tool.main(["--mutations", "91", "--json"]) == 1
    result = json.loads(capsys.readouterr().out)
    assert (result["changed_records_checked"], len(result["gaps"])) == (0, 18)


def test_control_a_crash_on_a_changed_record_is_reported(monkeypatch, capsys) -> None:
    tool = _load()
    def brittle(receipt):
        if receipt != genuine:
            raise KeyError("x")
        return "verified"

    genuine = tool.load_kinds("protectmcp:decision")[0].receipt
    _only(tool, monkeypatch, brittle=lambda texts, keys: tool._python_verdicts(brittle, texts))
    assert tool.main(["--kinds", "protectmcp:decision", "--mutations", "5"]) == 1
    assert "0 accepted, 0 unchecked, 0 no-key, 5 crashes" in capsys.readouterr().out


def test_negctl_duplicate_kinds_are_refused_before_minting(monkeypatch, capsys) -> None:
    tool = _load()
    _only(tool, monkeypatch, standalone=tool.VERIFIERS["python-standalone"])
    minted = []
    mint = tool.mint

    def record(name):
        minted.append(name)
        return mint(name)

    monkeypatch.setattr(tool, "mint", record)
    assert tool.main(["--kinds", "protectmcp:decision, protectmcp:decision", "--mutations", "4"]) == 2
    assert "duplicate kind" in capsys.readouterr().err
    assert minted == []


def test_clean_run_exits_zero_and_records_are_distinct(monkeypatch, capsys) -> None:
    tool = _load()
    texts: list[str] = []

    def exact(batch, keys):
        texts.extend(batch)
        return ["verified" if json.loads(t) == genuine else "unverified" for t in batch]

    genuine = tool.load_kinds("protectmcp:decision")[0].receipt
    _only(tool, monkeypatch, exact=exact)
    assert tool.main(["--kinds", "protectmcp:decision", "--mutations", "2500"]) == 0
    assert len(texts) == len(set(texts)) == 2501
    assert "2500 distinct of 2500 asked" in capsys.readouterr().out
    signatures = [json.loads(t)["signature"] for t in texts]
    assert 0 < sum(s != genuine["signature"] for s in signatures) < 2500


def test_a_missing_verifier_is_not_measured_rather_than_passed(monkeypatch, tmp_path, capsys) -> None:
    tool = _load()
    monkeypatch.setattr(tool, "TS_DIST", tmp_path / "absent.js")
    assert tool.main(["--mutations", "18"]) == 2
    err = capsys.readouterr().err
    assert "not measured" in err
    assert "missing: npm ci && npm run build" in err


def test_an_unknown_kind_is_refused() -> None:
    tool = _load()
    with pytest.raises(ValueError, match="unknown kind 'nope'"):
        tool.load_kinds("nope")


# === a skipped check is not a refusal ===


def test_control_a_signature_blind_standalone_verifier_is_caught_on_the_chain_member(monkeypatch) -> None:
    tool = _load()
    kind = tool.load_kinds("protectmcp:decision")[0]
    changed = json.loads(json.dumps(kind.receipt))
    changed["payload"]["previousReceiptHash"] = "1" + "0" * 63
    texts = [json.dumps(changed)]
    assert tool.python_standalone(texts, kind.keys) == ["unverified"]
    monkeypatch.setattr(tool.standalone, "verify_signature", lambda *_a: ("PASS", "forced"))
    assert tool.python_standalone(texts, kind.keys) == ["unchecked"]
    _only(tool, monkeypatch, standalone=tool.python_standalone)
    monkeypatch.setattr(tool, "change", lambda _kind, _rng: changed)
    findings = tool.run([kind], 1, seed=0)
    assert [(f["kind"], f["verdict"]) for f in findings] == [("protectmcp:decision", "unchecked")]


def test_a_skip_only_oracle_result_is_unchecked(monkeypatch) -> None:
    tool = _load()
    axes = [SimpleNamespace(axis="signature", result="PASS"), SimpleNamespace(axis="extra", result="SKIPPED")]
    result = SimpleNamespace(verdict="unverified", axes=axes)
    monkeypatch.setattr(tool.runner, "verify_inputs", lambda *_a: result)
    assert tool.python_oracle(["{}"], None) == ["unchecked"]
    axes[0].result = "FAIL"
    assert tool.python_oracle(["{}"], None) == ["unverified"]


def _stub_dist(tool, monkeypatch, tmp_path, verify: str) -> None:
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    stub = tmp_path / "index.js"
    stub.write_text(f"module.exports = {{ADAPTERS: [], parseJsonPreservingFloats: JSON.parse, verify: {verify}}};")
    monkeypatch.setattr(tool, "TS_DIST", stub)


def test_a_skip_only_typescript_result_is_unchecked(monkeypatch, tmp_path) -> None:
    tool = _load()
    _stub_dist(tool, monkeypatch, tmp_path, """(r) => ({verdict: 'unverified', axes: [
        {axis: 'signature', result: r.s}, {axis: 'extra', result: 'SKIPPED'}]})""")
    assert tool.typescript(['{"s": "PASS"}', '{"s": "FAIL"}'], None) == ["unchecked", "unverified"]


def test_a_changed_key_name_is_counted_apart_from_a_refusal(monkeypatch, capsys) -> None:
    tool = _load()
    kind = tool.load_kinds("aerf")[0]
    changed = json.loads(json.dumps(kind.receipt))
    changed["key_id"] = "0" * len(changed["key_id"])
    assert tool.python_oracle([json.dumps(changed)], kind.keys) == ["no-key"]
    _only(tool, monkeypatch, oracle=tool.python_oracle)
    monkeypatch.setattr(tool, "change", lambda _kind, _rng: changed)
    assert tool.main(["--kinds", "aerf", "--mutations", "1"]) == 0
    assert "0 accepted, 0 unchecked, 1 no-key, 0 crashes" in capsys.readouterr().out


def test_expiry_is_no_refusal_and_no_open_check(monkeypatch) -> None:
    tool = _load()
    axes: list[dict] = []
    monkeypatch.setattr(tool.standalone, "run_structured", lambda *_a: {"verdict": "unverified", "axes": axes})
    axes[:] = [{"name": "expiry", "result": "FAIL"}, {"name": "anchors", "result": "SKIPPED"}]
    assert tool.python_standalone(["{}"], None) == ["unanchored"]
    axes[1]["name"] = "chain"
    assert tool.python_standalone(["{}"], None) == ["unchecked"]


# === exit codes, words and counts ===


def test_only_known_words_are_accepted() -> None:
    tool = _load()
    assert [tool.is_accepted(w) for w in ("verified", "verified_keyed", "unanchored")] == [True] * 3
    assert [tool.is_accepted(w) for w in ("verified_xyz", "unchecked", "unverified", "")] == [False] * 4


@pytest.mark.parametrize("count", ["0", "17"])
def test_a_run_that_leaves_a_kind_untried_is_not_measured(monkeypatch, capsys, count) -> None:
    tool = _load()
    _only(tool, monkeypatch, exact=lambda texts, keys: ["verified" if len(texts) == 1 else "unverified"] * len(texts))
    assert tool.main(["--mutations", count]) == 2
    assert "leaves some of 18 kinds untried" in capsys.readouterr().err


def _raise(exc):
    raise exc


@pytest.mark.parametrize("verify", [
    lambda texts, keys: _raise(json.JSONDecodeError("bad", "", 0)),
    lambda texts, keys: _raise(FileNotFoundError("vector")),
    lambda texts, keys: ["verified"],
], ids=["bad-json", "missing-file", "short-answer"])
def test_an_error_in_the_run_exits_two_not_one(monkeypatch, capsys, verify) -> None:
    tool = _load()
    _only(tool, monkeypatch, broken=verify)
    try:
        code = tool.main(["--mutations", "91"])
    except Exception as exc:
        pytest.fail(f"uncaught {type(exc).__name__}, which exits 1")
    assert code == 2
    assert "not measured" in capsys.readouterr().err


def test_an_unknown_kind_exits_two(monkeypatch, capsys) -> None:
    tool = _load()
    _only(tool, monkeypatch)
    try:
        code = tool.main(["--kinds", "nope"])
    except SystemExit as exc:
        pytest.fail(f"SystemExit with a text, which exits 1: {exc}")
    assert code == 2
    assert "unknown kind 'nope'" in capsys.readouterr().err


def test_a_hanging_node_is_not_measured(monkeypatch, tmp_path, capsys) -> None:
    tool = _load()
    _stub_dist(tool, monkeypatch, tmp_path, """() => {
        const end = Date.now() + 5000; while (Date.now() < end);
        return {verdict: 'verified', axes: []}; }""")
    _only(tool, monkeypatch, typescript=tool.typescript)
    monkeypatch.setattr(tool, "NODE_TIMEOUT", 0.5, raising=False)
    assert tool.main(["--kinds", "protectmcp:decision", "--mutations", "1"]) == 2
    assert "TimeoutExpired" in capsys.readouterr().err


def test_a_dist_older_than_its_sources_is_not_measured(monkeypatch, tmp_path) -> None:
    tool = _load()
    source, dist = tmp_path / "src" / "a.ts", tmp_path / "index.js"
    source.parent.mkdir()
    source.write_text("")
    dist.write_text("")
    monkeypatch.setattr(tool, "TS_SOURCE", source.parent, raising=False)
    monkeypatch.setattr(tool, "TS_DIST", dist)
    os.utime(source, (1000, 1000))
    os.utime(dist, (2000, 2000))
    assert not any("dist" in m for m in tool.missing_tools())
    os.utime(source, (3000, 3000))
    assert any("sources are newer than dist" in m for m in tool.missing_tools())


def test_the_report_explains_its_words_and_counts_each_kind(monkeypatch, capsys) -> None:
    tool = _load()
    acta = json.dumps(tool.load_kinds("acta")[0].receipt, ensure_ascii=False)
    _only(tool, monkeypatch, picky=lambda texts, keys: [
        "unverified" if t == acta or len(texts) > 1 else "verified" for t in texts])
    assert tool.main(["--kinds", "acta,protectmcp:decision,w3c-vc", "--mutations", "31", "--seed", "5"]) == 1
    out = capsys.readouterr().out
    assert "unanchored = " in out and "no time anchor is proven" in out
    assert "no-key = " in out and "unchecked = " in out and "A gap is " in out and "Expiry never changes a verdict" in out
    assert "| acta | unverified | 0 |" in out
    assert "| protectmcp:decision | verified | 10 |" in out
    assert "20 distinct of 31 asked" in out
    assert "no changed record tried, no verifier accepts the genuine one: acta" in out
    assert "seed: 5" in out
    assert "proven by every" not in out


def test_help_explains_unanchored(capsys) -> None:
    tool = _load()
    with pytest.raises(SystemExit):
        tool.main(["--help"])
    assert "unanchored = " in capsys.readouterr().out


def test_the_docs_name_the_command_its_words_and_the_open_gaps() -> None:
    text = " ".join(_DOCS.read_text(encoding="utf-8").split())
    assert "python tools/conformance_run_all.py --kinds all" in text
    assert "`unanchored` means" in text and "`unchecked` means" in text and "`no-key` means" in text
    cells = len(KIND_NAMES) * len(VERIFIER_NAMES)
    assert f"{len(KNOWN_GAPS)} of the {cells} cells are open gaps" in text


def test_signed_proof_members_of_w3c_vc_are_changed_too() -> None:
    tool = _load()
    kind = tool.load_kinds("w3c-vc")[0]
    signed = {p[1] for p in kind.signed_paths if p[0] == "proof"}
    assert signed == set(kind.receipt["proof"]) - {"proofValue"}


def test_ci_runs_this_test_when_the_tool_or_its_inputs_change() -> None:
    text = (_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    python_filter = text.split("            python:\n", 1)[1].split("            typescript:\n", 1)[0]
    for path in ("tools/conformance_run_all.py", "verifier/registry/**",
                 "verifier/conformance-vectors/**", "typescript/src/verifier/**"):
        assert f"- '{path}'" in python_filter, path


# === the verdict words and signing boundary come from the verifier ===

_WORDS = ("VERDICT_VERIFIED", "VERDICT_VERIFIED_KEYED", "VERDICT_UNVERIFIED")


def _load_with_planted_words(monkeypatch):
    for name in _WORDS:
        monkeypatch.setattr(core, name, f"planted-{name}")
    return _load()


def test_negctl_accepted_words_come_from_the_oracle(monkeypatch) -> None:
    tool = _load_with_planted_words(monkeypatch)
    assert tool.is_accepted(core.VERDICT_VERIFIED)
    assert tool.is_accepted(core.VERDICT_VERIFIED_KEYED)
    assert not tool.is_accepted("never-heard-of")


def test_negctl_only_the_oracle_refusal_word_is_split_by_axis(monkeypatch) -> None:
    tool = _load_with_planted_words(monkeypatch)
    refused = core.VERDICT_UNVERIFIED
    assert tool._word(refused, [("signature", "FAIL")]) == refused
    assert tool._word(refused, [("signature", "SKIPPED")]) == "no-key"
    assert tool._word(refused, [("chain", "SKIPPED")]) == "unchecked"


def test_negctl_a_run_excludes_the_oracle_refusal_word(monkeypatch) -> None:
    tool = _load_with_planted_words(monkeypatch)
    kind = tool.load_kinds("protectmcp:decision")[0]
    genuine = json.dumps(kind.receipt, ensure_ascii=False)

    def answer(word):
        def verify(texts, _keys):
            return [core.VERDICT_VERIFIED if t == genuine else word for t in texts]

        return verify

    refusing = answer(core.VERDICT_UNVERIFIED)
    _only(tool, monkeypatch, refusing=refusing, skipping=answer("unchecked"))
    findings = tool.run([kind], 1, seed=0)
    assert [(f["verifier"], f["verdict"]) for f in findings] == [
        ("skipping", "unchecked")
    ]


def _summary_of_kind_answering(monkeypatch, word):
    tool = _load_with_planted_words(monkeypatch)
    kind = tool.load_kinds("protectmcp:decision")[0]
    said = getattr(core, word) if word else "unanchored"
    kind.verdicts = dict.fromkeys(tool.VERIFIERS, said)
    return tool.summary([kind], [])


@pytest.mark.parametrize(
    "word, everywhere",
    [("VERDICT_VERIFIED", 1), ("VERDICT_VERIFIED_KEYED", 0)],
)
def test_negctl_summary_counts_the_oracle_verified_word(
    monkeypatch, word, everywhere
) -> None:
    result = _summary_of_kind_answering(monkeypatch, word)
    assert result["kinds_without_gap"] == 1
    assert result["kinds_verified_everywhere"] == everywhere


def test_summary_does_not_count_unanchored_as_verified(monkeypatch) -> None:
    result = _summary_of_kind_answering(monkeypatch, None)
    assert result["kinds_without_gap"] == 1
    assert result["kinds_verified_everywhere"] == 0


def test_negctl_aerf_mutations_follow_the_adapter_projection(monkeypatch) -> None:
    monkeypatch.setattr(aerf, "_STRIP", (*aerf._STRIP, "action"))
    tool = _load()
    kind = tool.load_kinds("aerf")[0]
    members = {path[0] for path in kind.signed_paths}
    assert members == set(kind.receipt) - set(aerf._STRIP)
    assert "action" not in members


def test_aerf_signed_members_are_changed() -> None:
    kind = _load().load_kinds("aerf")[0]
    assert ("action",) in kind.signed_paths
    assert ("signature",) not in kind.signed_paths


def test_negctl_a_failing_tool_probe_is_not_measured(monkeypatch, capsys) -> None:
    tool = _load()

    def denied():
        raise PermissionError("planted stat failure")

    monkeypatch.setattr(tool, "TS_DIST", SimpleNamespace(exists=denied))
    try:
        code = tool.main(["--mutations", "91"])
    except OSError as exc:
        code = f"uncaught {type(exc).__name__}"
    assert code == 2
    err = capsys.readouterr().err
    assert "not measured: PermissionError" in err
    assert "Traceback" not in err
