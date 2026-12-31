"""Strict JSON ingest (criterion 419): duplicate members fail closed.

Every receipt- and record-parsing path rejects a duplicated member name at ANY
depth as a terminal parse failure, before hashing or signature checks, since
last-wins ingest would hash the bytes an attacker kept.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from asqav import strict_json
from asqav.verifier import verify_receipt as vr

_CORPUS = Path(__file__).resolve().parents[2] / "verifier" / "conformance-vectors"


@pytest.mark.parametrize("bound", [2**9, strict_json.MAX_CANONICAL_INTEGER, 2**63])
def test_integer_literal_limit_tracks_canonical_bound(bound):
    tree = ast.parse(Path(strict_json.__file__).read_text())
    assignments = [
        node for node in tree.body if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "_MAX_INTEGER_LITERAL"
                for t in node.targets)
    ]
    assert len(assignments) == 1
    assignment = assignments[0]
    namespace = {"MAX_CANONICAL_INTEGER": bound}
    exec(compile(ast.Module(body=[assignment], type_ignores=[]), "<limit>", "exec"), namespace)
    assert namespace["_MAX_INTEGER_LITERAL"] == len(str(-bound))


@pytest.mark.parametrize("sign", [-1, 1])
def test_canonical_integer_limits(sign):
    bound = strict_json.MAX_CANONICAL_INTEGER
    assert strict_json.loads(str(sign * bound)) == sign * bound
    with pytest.raises(strict_json.UnsafeIntegerError):
        strict_json.loads(str(sign * (bound + 1)))
    with pytest.raises(strict_json.ProfileIntegerError):
        strict_json.loads_profile(str(sign * bound))
    limit = len(str(-bound))
    overlong = str(sign * bound).ljust(limit + 1, "0")
    with pytest.raises(strict_json.UnsafeIntegerError) as error:
        strict_json.loads(overlong)
    assert overlong not in str(error.value)
    assert overlong[:limit] + "..." in str(error.value)
    padded = ("-" if sign < 0 else "") + "0" * 5000 + str(bound)
    assert strict_json.reject_unsafe_integer(padded) == sign * bound
    misplaced = "0" * 24 + ("-" if sign < 0 else "+") + "1"
    with pytest.raises(ValueError, match="invalid"):
        strict_json.reject_unsafe_integer(misplaced)


@pytest.mark.parametrize("load", [strict_json.loads, strict_json.loads_profile])
@pytest.mark.parametrize("prefix", ["", "-"])
def test_NEGCTL_overlong_integer_raises_bounded_typed_error(load, prefix):
    literal = prefix + "9" * 5000
    with pytest.raises(ValueError) as error:
        load(literal)
    assert isinstance(error.value, strict_json.UnsafeIntegerError)
    assert "outside the canonical integer range" in str(error.value)
    assert literal not in str(error.value)


    # A duplicated member name at the top level raises the terminal error.
def test_top_level_duplicate_member_rejected() -> None:
    with pytest.raises(strict_json.DuplicateMemberError):
        strict_json.loads('{"payload": {"a": 1}, "payload": {"a": 2}}')


    # A duplicated member name nested inside an object raises too.
def test_nested_duplicate_member_rejected() -> None:
    with pytest.raises(strict_json.DuplicateMemberError):
        strict_json.loads('{"payload": {"digest": {"hash": "x", "hash": "y"}}}')


    # Depth does not weaken the gate: a duplicate five levels down is terminal.
def test_deeply_nested_duplicate_member_rejected() -> None:
    text = '{"a": {"b": {"c": {"d": [{"e": 1, "e": 2}]}}}}'
    with pytest.raises(strict_json.DuplicateMemberError):
        strict_json.loads(text)


    # Duplicates inside an array element are rejected at any depth.
def test_duplicate_member_inside_array_element_rejected() -> None:
    with pytest.raises(strict_json.DuplicateMemberError):
        strict_json.loads('{"list": [{"k": 1}, {"k": 2, "k": 3}]}')


    # The same name in SIBLING objects is legal; only one object scope counts.
def test_same_name_in_sibling_objects_is_allowed() -> None:
    out = strict_json.loads('{"list": [{"k": 1}, {"k": 2}]}')
    assert out == {"list": [{"k": 1}, {"k": 2}]}


    # Clean documents parse exactly like the stdlib decoder.
def test_clean_documents_parse_like_stdlib() -> None:
    samples = [
        "{}",
        '{"a": 1, "b": [true, false, null], "c": {"d": "e"}}',
        '{"nested": [[[[1]]]], "mix": [{"x": [2, {"y": 3}]}]}',
        '[1, 2, {"a": {"b": [3]}}]',
    ]
    for text in samples:
        assert strict_json.loads(text) == json.loads(text), text


    # The object_pairs_hook is reserved for duplicate rejection, never overridden.
def test_loads_refuses_a_caller_object_pairs_hook() -> None:
    with pytest.raises(ValueError):
        strict_json.loads("{}", object_pairs_hook=dict)


    # The standalone verifier parses with the same gate (self-contained copy).
def test_standalone_verifier_rejects_duplicate_members() -> None:
    with pytest.raises(vr.VerifierInputError, match="duplicate JSON member name"):
        vr._parse_object('{"payload": 1, "payload": 2}', "receipt.json")


    # A duplicate key in the standalone path raises before any hashing runs.
def test_standalone_duplicate_member_is_terminal_before_hashing() -> None:
    text = '{"payload": {"type": "protectmcp:decision"}, "payload": {"type": "evil"}}'
    with pytest.raises(vr.DuplicateMemberError):
        json.loads(text, object_pairs_hook=vr._reject_duplicate_members)


    # The OTel GenAI door recovers a receipt only when its JSON is duplicate-free.
def test_doors_otel_receipt_rejects_duplicate_members() -> None:
    from asqav import doors

    attrs = {doors.OTEL_RECEIPT_ATTR: '{"a": 1, "a": 2}'}
    with pytest.raises(strict_json.DuplicateMemberError):
        doors.receipt_from_otel_genai_attributes(attrs)


    # Both corpus duplicate-member vectors are terminal parse failures.
@pytest.mark.parametrize("vec", ["asqav-11-dup-member-toplevel", "asqav-13-dup-member-nested"])
def test_corpus_duplicate_member_vectors_never_parse(vec: str) -> None:
    raw = (_CORPUS / vec / "receipt.json").read_text()
    with pytest.raises(strict_json.DuplicateMemberError):
        strict_json.loads(raw)


    # A mutated receipt with a duplicated member never verifies through the runner.
@pytest.mark.parametrize("vec", ["asqav-11-dup-member-toplevel", "asqav-13-dup-member-nested"])
def test_corpus_duplicate_member_vectors_never_verify(vec: str) -> None:
    from asqav.verifier.oracle.runner import run_one

    outcome = run_one(_CORPUS / vec, "asqav-native", "unverified", "duplicate_member", "unverifiable")
    assert outcome.ok
    assert outcome.actual_verdict == "unverified"
    assert outcome.actual_failure_class == "unverifiable"
    assert "terminal parse failure before any hashing" in outcome.detail


# --- Integers past +/-2**53: the strict door's second refusal (finding 8) ---


    # An integer with no exact double would canonicalise two ways across the SDKs.
@pytest.mark.parametrize(
    "literal",
    ["9007199254740993", "-9007199254740993", "1000000000000000000000"],
)
def test_integer_outside_the_canonical_range_rejected(literal: str) -> None:
    with pytest.raises(strict_json.UnsafeIntegerError):
        strict_json.loads('{"n": %s}' % literal)


    # 2**53 is exactly representable; the upstream corpus pins it canonical.
@pytest.mark.parametrize(
    "literal",
    ["9007199254740991", "9007199254740992", "-9007199254740992", "0"],
)
def test_integer_inside_the_canonical_range_accepted(literal: str) -> None:
    assert strict_json.loads('{"n": %s}' % literal) == {"n": int(literal)}


    # The conformant workaround the draft's section 4 tells callers to use.
def test_the_same_value_as_a_json_string_is_accepted() -> None:
    assert strict_json.loads('{"n": "9007199254740993"}') == {"n": "9007199254740993"}


    # Nesting depth does not matter; the parse hook sees every literal.
def test_nested_unsafe_integer_rejected() -> None:
    with pytest.raises(strict_json.UnsafeIntegerError):
        strict_json.loads('{"a": {"b": [1, 2, {"c": 9007199254740993}]}}')


    # The one-file standalone verifier carries its own copy of the hook.
def test_standalone_verifier_rejects_an_unsafe_integer() -> None:
    with pytest.raises(vr.VerifierInputError, match="canonical integer range"):
        vr._parse_object('{"n": 9007199254740993}', "receipt")
    assert vr._parse_object('{"n": 9007199254740992}', "receipt") == {"n": 9007199254740992}


# --- Profile range +/-(2**53 - 1): explicit entry, shared loads unchanged ---


    # The profile admits the largest safe integer on both signs, nested or not.
@pytest.mark.parametrize(
    "text",
    [
        '{"n": 9007199254740991}',
        '{"n": -9007199254740991}',
        '{"a": {"b": [1, {"c": 9007199254740991}]}}',
    ],
)
def test_profile_ingest_accepts_the_safe_interval(text: str) -> None:
    assert strict_json.loads_profile(text) == strict_json.loads(text)


    # Exactly representable +/-2**53 is outside the profile interval and refuses.
@pytest.mark.parametrize(
    "text",
    [
        '{"n": 9007199254740992}',
        '{"n": -9007199254740992}',
        '{"a": {"b": [1, {"c": -9007199254740992}]}}',
    ],
)
def test_profile_ingest_refuses_the_excluded_boundary(text: str) -> None:
    with pytest.raises(
        strict_json.ProfileIntegerError, match=r"profile range \+/-\(2\*\*53 - 1\)"
    ):
        strict_json.loads_profile(text)


    # Values with no exact double refuse first at the shared guard underneath.
@pytest.mark.parametrize("literal", ["9007199254740993", "-9007199254740993"])
def test_profile_ingest_refuses_beyond_the_boundary(literal: str) -> None:
    with pytest.raises(strict_json.UnsafeIntegerError):
        strict_json.loads_profile('{"n": %s}' % literal)


    # Decimal/exponent spellings of the excluded boundary cannot bypass the check.
@pytest.mark.parametrize("literal", ["9007199254740992.0", "9.007199254740992e15"])
def test_profile_ingest_refuses_float_spellings_of_the_boundary(literal: str) -> None:
    with pytest.raises(strict_json.ProfileIntegerError):
        strict_json.loads_profile('{"n": %s}' % literal)


    # The string twin, booleans and fractional floats are unchanged; 5.0 is
    # refused: its digits were never validated as an integer (684 task 1).
def test_profile_ingest_keeps_strings_booleans_and_fractions() -> None:
    assert strict_json.loads_profile('{"n": "9007199254740993"}') == {
        "n": "9007199254740993"
    }
    assert strict_json.loads_profile('{"a": true, "b": 3.14}') == {"a": True, "b": 3.14}
    with pytest.raises(strict_json.ProfileIntegerError):
        strict_json.loads_profile('{"n": 5.0}')


    # The shared generic entry accepts +/-2**53: foreign compatibility control.
@pytest.mark.parametrize("literal", ["9007199254740992", "-9007199254740992"])
def test_generic_ingest_still_accepts_the_excluded_boundary(literal: str) -> None:
    assert strict_json.loads('{"n": %s}' % literal) == {"n": int(literal)}


    # A digest-covered number whose raw lexeme is not an exact integer parses
    # silently without the lexeme rule: the digest would bind unvalidated digits.
def test_profile_ingest_refuses_non_integer_lexeme() -> None:
    with pytest.raises(strict_json.ProfileIntegerError):
        strict_json.loads_profile('{"n":9007199254740991.0000001}')
