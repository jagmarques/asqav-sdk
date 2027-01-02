"""The PreToolUse gate cache predicate, verify budget and decision vocabulary.

Offline: the signer is a stub, the JWK Set is minted here and every fetch is
monkeypatched, so a green run is about the gate, not api.asqav.com.
"""

from __future__ import annotations

import base64
import json
import time
from types import SimpleNamespace
from typing import Any

import pytest
from typer.testing import CliRunner

from asqav import cli_hook
from asqav.cli import app
from asqav.verifier import verify_receipt as vr

runner = CliRunner()

_PRETOOL_EVENT = {
    "session_id": "s9",
    "tool_use_id": "toolu_hook",
    "tool_name": "Write",
    "tool_input": {"file_path": "/tmp/f", "content": "hi"},
}
ORG = "org-hook"
AGENT = "agt_hook"


@pytest.fixture(autouse=True)
def _identity(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("ASQAV_API_KEY", "sk_test_hook")
    monkeypatch.setenv("ASQAV_AGENT_ID", AGENT)
    monkeypatch.setenv(cli_hook._JWKS_CACHE_ENV, str(tmp_path / "jwks-cache.json"))
    monkeypatch.delenv(cli_hook._DEADLINE_ENV, raising=False)


class _Sig:
    def __init__(self, signature_id: str, payload: Any = None, signature: Any = None, anchors=None):
        self.signature_id = signature_id
        self.payload = payload
        self.signature = signature
        self.anchors = anchors


def _ml_dsa_65():
    pytest.importorskip("dilithium_py")
    from dilithium_py.ml_dsa import ML_DSA_65

    return ML_DSA_65


def _payload(decision: str = "allow", **extra: Any) -> dict:
    from datetime import datetime, timezone

    payload = {
        "type": "protectmcp:decision",
        "issued_at": datetime.now(timezone.utc).isoformat(),
        "issuer_id": ORG,
        "agent_id": AGENT,
        "action_ref": "sha256:" + "8" * 64,
        "payload_digest": {"hash": "8" * 64, "size": 512},
        "policy_digest": "sha256:" + "3" * 64,
        "previousReceiptHash": "0" * 64,
        "decision": decision,
        "invocation_ref": "toolu_hook",
    }
    payload.update(extra)
    return payload


def _live_digest() -> str:
    """The digest the gate computes for this file's pretool event."""
    body = cli_hook._build_body(
        action_type="tool:Write",
        context={"tool_input": {"file_path": "/tmp/f", "content": "hi"}},
        session_id="s9",
        agent_id=AGENT,
        compliance_fields={
            "compliance_mode": True,
            "receipt_type": "protectmcp:decision",
            "policy_decision": "permit",
            "capture_topology": "in_process_sdk",
            "trace_id": "s9",
        },
        clear_context=False,
    )
    return body["hash"]


def _signed(payload: dict, sk: bytes, ml) -> dict:
    sig = ml.sign(sk, vr.canonical_json(payload))
    return {"alg": "ML-DSA-65", "kid": ORG, "sig": base64.b64encode(sig).decode()}


def _row(pk: bytes, kid: str, *, thumbprint: str | None = None) -> dict:
    row = {
        "kid": kid,
        "agent_id": AGENT,
        "issuer_id": ORG,
        "org_id": ORG,
        "alg": "ML-DSA-65",
        "kty": "AKP",
        "public_key": base64.b64encode(pk).decode(),
        "status": "active",
        "revoked_at": None,
    }
    if thumbprint is not None:
        row["key_thumbprint"] = thumbprint
    return row


def _gate_with(monkeypatch, sig: _Sig, jwks: dict, fetch_calls: list | None = None):
    monkeypatch.setattr(cli_hook, "_sign_event", lambda **_k: (sig, _live_digest()))

    def fake_fetch(_timeout: float) -> dict:
        if fetch_calls is not None:
            fetch_calls.append(_timeout)
        return jwks

    monkeypatch.setattr(cli_hook, "_fetch_jwks", fake_fetch)
    return runner.invoke(app, ["hook", "pretool"], input=json.dumps(_PRETOOL_EVENT))


# === the cache predicate reads the signed thumbprint first (447c) ===


def test_a_rotated_key_refreshes_the_cache_instead_of_blocking_for_a_day(monkeypatch) -> None:
    ml = _ml_dsa_65()
    old_pk, _old_sk = ml.keygen()
    new_pk, new_sk = ml.keygen()
    new_thumb = vr.thumbprint_for_key(alg="ML-DSA-65", public_key=new_pk)
    old_thumb = vr.thumbprint_for_key(alg="ML-DSA-65", public_key=old_pk)
    payload = _payload("allow", key_thumbprint=new_thumb)
    payload["action_ref"] = _live_digest()
    sig = _Sig("sig_rotated", payload, _signed(payload, new_sk, ml), [])
    # The cache predates rotation: same agent_id, a key the receipt never binds.
    cli_hook._write_jwks_cache({"keys": [_row(old_pk, "k-old", thumbprint=old_thumb)]})
    calls: list = []
    live = {"keys": [_row(old_pk, "k-old", thumbprint=old_thumb),
                     _row(new_pk, "k-new", thumbprint=new_thumb)]}
    result = _gate_with(monkeypatch, sig, live, calls)
    assert result.exit_code == 0, result.output
    assert len(calls) == 1, "the stale cache answered 'present' and the refresh never fired"
    assert "permit sig_rotated" in result.output


def test_the_agent_bind_still_answers_when_the_directory_publishes_no_thumbprint(monkeypatch) -> None:
    ml = _ml_dsa_65()
    pk, sk = ml.keygen()
    payload = _payload("allow", key_thumbprint=vr.thumbprint_for_key(alg="ML-DSA-65", public_key=pk))
    payload["action_ref"] = _live_digest()
    sig = _Sig("sig_nothumb", payload, _signed(payload, sk, ml), [])
    live = {"keys": [_row(pk, "k-live")]}
    calls: list = []
    first = _gate_with(monkeypatch, sig, live, calls)
    assert first.exit_code == 0, first.output
    assert len(calls) == 1
    second = _gate_with(monkeypatch, sig, live, calls)
    assert second.exit_code == 0, second.output
    assert len(calls) == 1, "a thumbprint-free directory forced a re-fetch on every call"


def test_a_receipt_naming_no_key_is_refreshed_once_then_blocked_with_a_reason(monkeypatch) -> None:
    ml = _ml_dsa_65()
    pk, sk = ml.keygen()
    payload = _payload("allow")
    payload.pop("agent_id")
    envelope_sig = _signed(payload, sk, ml)
    envelope_sig["kid"] = ""
    sig = _Sig("sig_anon", payload, envelope_sig, [])
    cli_hook._write_jwks_cache({"keys": [_row(pk, "k-live")]})
    calls: list = []
    result = _gate_with(monkeypatch, sig, {"keys": [_row(pk, "k-live")]}, calls)
    assert result.exit_code == 2, result.output
    assert len(calls) == 1, f"expected exactly one refresh, got {len(calls)}"
    assert "names no key" in result.output


def test_a_key_the_refreshed_set_does_not_publish_blocks_with_that_reason(monkeypatch) -> None:
    ml = _ml_dsa_65()
    pk, sk = ml.keygen()
    other_pk, _other_sk = ml.keygen()
    payload = _payload("allow", key_thumbprint=vr.thumbprint_for_key(alg="ML-DSA-65", public_key=pk))
    sig = _Sig("sig_absent", payload, _signed(payload, sk, ml), [])
    live = {"keys": [_row(other_pk, "k-other",
                          thumbprint=vr.thumbprint_for_key(alg="ML-DSA-65", public_key=other_pk))]}
    cli_hook._write_jwks_cache(live)
    calls: list = []
    result = _gate_with(monkeypatch, sig, live, calls)
    assert result.exit_code == 2, result.output
    assert len(calls) == 1
    assert "thumbprint" in result.output and "blocking tool call" in result.output


def test_the_predicate_prefers_the_thumbprint_over_the_agent_id() -> None:
    ml = _ml_dsa_65()
    old_pk, _ = ml.keygen()
    new_pk, _ = ml.keygen()
    stale = {"keys": [_row(old_pk, "k-old",
                           thumbprint=vr.thumbprint_for_key(alg="ML-DSA-65", public_key=old_pk))]}
    payload = _payload("allow", key_thumbprint=vr.thumbprint_for_key(alg="ML-DSA-65", public_key=new_pk))
    assert cli_hook._key_present(stale, payload) is False


# === the wire decision vocabulary (447d) ===


def _gate_for_decision(monkeypatch, decision: str):
    ml = _ml_dsa_65()
    pk, sk = ml.keygen()
    payload = _payload(decision)
    payload["action_ref"] = _live_digest()
    if decision != "allow":
        payload["type"] = "protectmcp:lifecycle"
    sig = _Sig(f"sig_{decision}", payload, _signed(payload, sk, ml), [])
    return _gate_with(monkeypatch, sig, {"keys": [_row(pk, "k-live")]})


def test_an_allow_receipt_prints_permit_and_exits_zero(monkeypatch) -> None:
    result = _gate_for_decision(monkeypatch, "allow")
    assert result.exit_code == 0, result.output
    assert "permit sig_allow" in result.output


def test_an_observation_receipt_is_blocked_as_non_permit(monkeypatch) -> None:
    result = _gate_for_decision(monkeypatch, "observation")
    assert result.exit_code == 2, result.output
    assert "non-permit" in result.output


def test_a_deny_receipt_is_announced_as_blocked_and_exits_two(monkeypatch) -> None:
    result = _gate_for_decision(monkeypatch, "deny")
    assert result.exit_code == 2, result.output
    assert "blocked sig_deny: deny" in result.output
    assert "signed" not in result.output


def test_a_rate_limit_receipt_is_announced_as_blocked_and_exits_two(monkeypatch) -> None:
    result = _gate_for_decision(monkeypatch, "rate_limit")
    assert result.exit_code == 2, result.output
    assert "blocked sig_rate_limit: rate_limit" in result.output
    assert "signed" not in result.output


# === the receipt must answer THIS request: agent, digest, freshness (578) ===


def _bound_gate(monkeypatch, *, agent_id: str = AGENT, issued_at: str | None = None,
                clear_context: bool = False, action_ref: str | None = None):
    """Gate a validly signed allow receipt, varying one binding at a time."""
    ml = _ml_dsa_65()
    pk, sk = ml.keygen()
    thumb = vr.thumbprint_for_key(alg="ML-DSA-65", public_key=pk)
    payload = _payload("allow", key_thumbprint=thumb, agent_id=agent_id)
    payload["action_ref"] = _live_digest() if action_ref is None else action_ref
    if issued_at is not None:
        payload["issued_at"] = issued_at
    sig = _Sig("sig_bound", payload, _signed(payload, sk, ml), [])
    monkeypatch.setattr(cli_hook, "_sign_event", lambda **k: (sig, "" if k.get("clear_context") else _live_digest()))
    monkeypatch.setattr(
        cli_hook, "_fetch_jwks", lambda _t: {"keys": [_row(pk, "k-live", thumbprint=thumb)]}
    )
    args = ["hook", "pretool"] + (["--clear-context"] if clear_context else [])
    return runner.invoke(app, args, input=json.dumps(_PRETOOL_EVENT))


def test_a_fresh_allow_bound_to_this_agent_and_action_passes(monkeypatch) -> None:
    result = _bound_gate(monkeypatch)
    assert result.exit_code == 0, result.output
    assert "permit sig_bound" in result.output


def test_a_receipt_signed_for_another_agent_is_refused(monkeypatch) -> None:
    result = _bound_gate(monkeypatch, agent_id="agt_someone_else")
    assert result.exit_code == 2, result.output
    assert "agent mismatch" in result.output and "blocking tool call" in result.output


@pytest.mark.parametrize(
    "age_seconds, note",
    [(13 * 86400, "13 days old"), (60, "one minute old"), (-600, "dated in the future")],
)
def test_a_receipt_outside_the_gate_window_is_refused(monkeypatch, age_seconds, note) -> None:
    from datetime import datetime, timedelta, timezone

    issued = datetime.now(timezone.utc) - timedelta(seconds=age_seconds)
    result = _bound_gate(monkeypatch, issued_at=issued.isoformat())
    assert result.exit_code == 2, f"{note}: {result.output}"
    assert "outside the gate deadline" in result.output


def test_clear_context_always_blocks_because_there_is_no_digest_to_bind(monkeypatch) -> None:
    assert "hash" not in cli_hook._build_body(
        action_type="tool:Write",
        context={"tool_input": {}},
        session_id="s9",
        agent_id=AGENT,
        compliance_fields={"compliance_mode": True},
        clear_context=True,
    )
    result = _bound_gate(monkeypatch, clear_context=True)
    assert result.exit_code == 2, result.output
    assert "digest does not match" in result.output


def test_clear_context_blocks_a_receipt_with_an_empty_digest(monkeypatch) -> None:
    """An empty action_ref equals the empty digest --clear-context sends."""
    result = _bound_gate(monkeypatch, clear_context=True, action_ref="")
    assert result.exit_code == 2, result.output
    assert "digest does not match" in result.output


# === the verification phase runs inside the deadline (447b) ===


def test_a_slow_jwks_phase_blocks_inside_the_deadline(monkeypatch) -> None:
    ml = _ml_dsa_65()
    pk, sk = ml.keygen()
    payload = _payload("allow")
    sig = _Sig("sig_slow", payload, _signed(payload, sk, ml), [])
    monkeypatch.setenv(cli_hook._DEADLINE_ENV, "0.5")
    monkeypatch.setattr(cli_hook, "_sign_event", lambda **_k: (sig, _live_digest()))

    def slow_fetch(_timeout: float) -> dict:
        time.sleep(5.0)
        return {"keys": [_row(pk, "k-live")]}

    monkeypatch.setattr(cli_hook, "_fetch_jwks", slow_fetch)
    started = time.monotonic()
    result = runner.invoke(app, ["hook", "pretool"], input=json.dumps(_PRETOOL_EVENT))
    elapsed = time.monotonic() - started
    assert result.exit_code == 2, result.output
    assert elapsed < 3.0, f"verification ran {elapsed:.2f}s past a 0.5s deadline"
    assert "deadline" in result.output and "blocking tool call" in result.output


def test_the_jwks_fetch_stops_at_the_page_cap(monkeypatch) -> None:
    assert cli_hook._JWKS_PAGE_CAP == 8
    pages: list[str] = []

    class _Resp:
        def __init__(self, url: str, offset: int) -> None:
            self._url = url
            self._offset = offset

        def geturl(self) -> str:
            return self._url

        def __enter__(self):
            return self

        def __exit__(self, *_exc) -> bool:
            return False

        def read(self) -> bytes:
            return json.dumps({"keys": [], "next_offset": self._offset + 1}).encode()

    def fake_urlopen(request, timeout=None):
        pages.append(request.full_url)
        offset = int(request.full_url.split("offset=")[-1]) if "offset=" in request.full_url else 0
        return _Resp(request.full_url, offset)

    monkeypatch.setattr(
        "asqav._http._NO_REDIRECT_OPENER", SimpleNamespace(open=fake_urlopen)
    )
    cli_hook._fetch_jwks(30.0)
    assert len(pages) == cli_hook._JWKS_PAGE_CAP, f"issued {len(pages)} requests"


def test_the_jwks_fetch_gives_up_when_its_total_budget_is_spent(monkeypatch) -> None:
    calls: list[float] = []

    class _Resp:
        def __init__(self, url: str) -> None:
            self._url = url

        def geturl(self) -> str:
            return self._url

        def __enter__(self):
            return self

        def __exit__(self, *_exc) -> bool:
            return False

        def read(self) -> bytes:
            return json.dumps({"keys": [], "next_offset": len(calls)}).encode()

    def slow_urlopen(request, timeout=None):
        calls.append(timeout)
        time.sleep(0.15)
        return _Resp(request.full_url)

    monkeypatch.setattr(
        "asqav._http._NO_REDIRECT_OPENER", SimpleNamespace(open=slow_urlopen)
    )
    started = time.monotonic()
    with pytest.raises(cli_hook.HookDeadlineExceeded):
        cli_hook._fetch_jwks(0.3)
    elapsed = time.monotonic() - started
    assert elapsed < 1.0, f"the fetch ran {elapsed:.2f}s against a 0.3s budget"
    assert max(calls) <= 0.3, f"a socket timeout above the whole budget: {calls}"
