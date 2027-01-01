"""Gates for acceptor-side admission control (criterion 472, B15).

Driven off the real conformance corpus: every receipt is signed by the corpus's
published keys, so a refusal comes from the rule under test. Each of the three
acceptor-only rules refuses a receipt the VERIFIER accepts.
"""
from __future__ import annotations

import base64
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from asqav.acceptor import check_peer_receipt
from asqav.verifier.oracle import ADAPTERS, verify
from asqav.verifier.oracle.core import VERDICT_VERIFIED, VERDICT_VERIFIED_KEYED

_CORPUS = Path(__file__).resolve().parents[2] / "verifier" / "conformance-vectors"


def _vec(name: str):
    """A corpus vector as (receipt, jwks, predecessor|None)."""
    d = _CORPUS / name
    receipt = json.loads((d / "receipt.json").read_text())
    jwks = json.loads((d / "jwks.json").read_text())
    pred_path = d / "predecessor.json"
    predecessor = json.loads(pred_path.read_text()) if pred_path.exists() else None
    return receipt, jwks, predecessor


# Signed fixtures: the acceptor rules refuse receipts the VERIFIER accepts, so
# an edited payload would fail the signature first; mint from the seed.

_SEED_PHRASE = b"asqav conformance corpus v1 seq-continuity signing seed"
_KID = "asqav-seq-vec-key"
_ISSUER = "Asqav Ltd"
_ZERO_DIGEST = hashlib.sha256(b"").hexdigest()


def _sk() -> Ed25519PrivateKey:
    return Ed25519PrivateKey.from_private_bytes(hashlib.sha256(_SEED_PHRASE).digest())


def _jcs(obj: object) -> bytes:
    return json.dumps(
        obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def _signed(action_ref: str = "act_1", previous: str = "0" * 64, **extra) -> dict:
    """A real, correctly signed asqav-native receipt carrying ``extra``."""
    payload = {
        "type": "protectmcp:decision",
        "v": 1,
        "mode": "payload",
        "issued_at": "2026-08-30T12:00:00+00:00",
        "issuer_id": _ISSUER,
        "agent_id": "agt_acceptor_001",
        "action_ref": action_ref,
        "payload_digest": {"hash": _ZERO_DIGEST, "size": 0},
        "policy_digest": f"sha256:{_ZERO_DIGEST}",
        "previousReceiptHash": previous,
        "decision": "allow",
        "tool_name": "demo.action",
    }
    payload.update(extra)
    return {
        "payload": payload,
        "signature": {
            "alg": "Ed25519",
            "kid": _KID,
            "sig": base64.b64encode(_sk().sign(_jcs(payload))).decode(),
        },
        "anchors": [],
    }


def _signed_jwks() -> dict:
    pub = _sk().public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    return {
        "keys": [
            {
                "kid": _KID,
                "issuer_id": _ISSUER,
                "alg": "Ed25519",
                "status": "active",
                "public_key": base64.b64encode(pub).decode(),
            }
        ]
    }


def _chained(first_extra: dict, second_extra: dict):
    """A predecessor and the successor that links to it, both signed."""
    first = _signed("act_1", "0" * 64, **first_extra)
    link = hashlib.sha256(_jcs(first["payload"])).hexdigest()
    second = _signed("act_2", link, **second_extra)
    return second, _signed_jwks(), first


class TestAdmitsWhatVerifies:
    def test_a_clean_peer_receipt_is_admitted(self) -> None:
        receipt, jwks, pred = _vec("asqav-17-seq-contiguous")
        got = check_peer_receipt(receipt, key_provider=jwks, predecessor=pred)
        assert got.accepted, got.reason
        assert got.first_failing_edge is None
        assert got.rule is None

    def test_the_admitted_receipt_really_did_verify(self) -> None:
        """Guards against admitting on a verdict the oracle never reached.

        Without this, a bug that defaulted `accepted` to True would still pass
        the test above.
        """
        receipt, jwks, pred = _vec("asqav-17-seq-contiguous")
        result = verify(receipt, ADAPTERS, key_provider=jwks, predecessor=pred)
        assert result.verdict in (VERDICT_VERIFIED, VERDICT_VERIFIED_KEYED)


class TestRefusesWhatDoesNotVerify:
    def test_a_withheld_receipt_gap_is_refused(self) -> None:
        receipt, jwks, pred = _vec("asqav-18-seq-gap")
        got = check_peer_receipt(receipt, key_provider=jwks, predecessor=pred)
        assert not got.accepted
        assert got.first_failing_edge == "seq"
        assert got.rule == "verifier"

    def test_a_substituted_key_is_refused(self) -> None:
        """The published key verifies the signature; only the binding fails.

        Exactly the case an acceptor must not wave through: nothing about the
        signature looks wrong.
        """
        receipt, jwks, _ = _vec("asqav-22-key-substituted")
        got = check_peer_receipt(receipt, key_provider=jwks)
        assert not got.accepted
        assert got.first_failing_edge == "key_binding"
        assert got.failure_class == "invalid"

    def test_the_refusal_names_one_edge_not_a_wall_of_axes(self) -> None:
        receipt, jwks, pred = _vec("asqav-18-seq-gap")
        got = check_peer_receipt(receipt, key_provider=jwks, predecessor=pred)
        assert got.first_failing_edge in {a.axis for a in
                                          verify(receipt, ADAPTERS, key_provider=jwks,
                                                 predecessor=pred).axes}


class TestExpiryIsAnAcceptorRule:
    """The verifier reports expiry on its own axis and never folds the verdict.

    That is right for a verifier and wrong for an acceptor, which is deciding
    about an action happening now. These tests pin the difference rather than
    assuming it, on receipts that genuinely verify.
    """

    def _expiring(self, when: datetime):
        stamp = when.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
        return _chained({"seq": 7}, {"seq": 8, "expires_at": stamp})

    def test_the_verifier_still_calls_an_expired_receipt_verified(self) -> None:
        """The premise the acceptor rule rests on, asserted rather than assumed.

        If the verifier ever starts folding expiry, this fails and says so
        instead of the rule below quietly becoming redundant.
        """
        doc, jwks, pred = self._expiring(datetime.now(timezone.utc) - timedelta(days=1))
        result = verify(doc, ADAPTERS, key_provider=jwks, predecessor=pred)
        expiry = result.axis("expiry")
        assert expiry is not None, "no expiry axis; the premise no longer holds"
        assert expiry.result == "FAIL", expiry.note
        assert result.verdict in (VERDICT_VERIFIED, VERDICT_VERIFIED_KEYED), (
            "the verifier folded expiry into the verdict; the acceptor rule is moot"
        )

    def test_an_expired_receipt_is_refused_by_the_acceptor(self) -> None:
        doc, jwks, pred = self._expiring(datetime.now(timezone.utc) - timedelta(days=1))
        got = check_peer_receipt(doc, key_provider=jwks, predecessor=pred)
        assert not got.accepted
        assert got.rule == "expiry", got.reason

    def test_an_unexpired_receipt_is_admitted(self) -> None:
        """The control. Without it the rule could refuse everything and pass."""
        doc, jwks, pred = self._expiring(datetime.now(timezone.utc) + timedelta(days=1))
        got = check_peer_receipt(doc, key_provider=jwks, predecessor=pred)
        assert got.accepted, got.reason

    def test_the_caller_supplied_clock_is_what_decides(self) -> None:
        """Pins that `now` is honoured, so the rule is testable without sleeping
        and an operator can reason about skew."""
        stamp = datetime(2030, 1, 1, tzinfo=timezone.utc)
        doc, jwks, pred = self._expiring(stamp)
        before = check_peer_receipt(
            doc, key_provider=jwks, predecessor=pred, now=stamp - timedelta(days=1)
        )
        after = check_peer_receipt(
            doc, key_provider=jwks, predecessor=pred, now=stamp + timedelta(days=1)
        )
        assert before.accepted, before.reason
        assert not after.accepted and after.rule == "expiry"

    def test_an_unreadable_expiry_is_refused_rather_than_ignored(self) -> None:
        doc, jwks, pred = _chained({"seq": 7}, {"seq": 8, "expires_at": "not-a-timestamp"})
        got = check_peer_receipt(doc, key_provider=jwks, predecessor=pred)
        assert not got.accepted
        assert got.rule == "expiry", got.reason


class TestSeqDowngrade:
    """A peer that carried a counter and stops is the one case where absence is
    not the legacy case: it is the transition that makes a gap uncheckable."""

    def test_dropping_seq_after_carrying_one_is_refused(self) -> None:
        doc, jwks, pred = _chained({"seq": 7}, {})
        assert isinstance(pred["payload"].get("seq"), int)
        assert doc["payload"].get("seq") is None
        got = check_peer_receipt(doc, key_provider=jwks, predecessor=pred)
        assert not got.accepted
        assert got.rule == "seq_downgrade", got.reason

    def test_a_peer_that_never_carried_seq_is_still_admitted(self) -> None:
        """Absence stays legal in general, or every receipt minted before the
        counter shipped would be refused by an acceptor."""
        doc, jwks, pred = _chained({}, {})
        got = check_peer_receipt(doc, key_provider=jwks, predecessor=pred)
        assert got.accepted, got.reason

    def test_a_contiguous_pair_is_admitted(self) -> None:
        """The control for the downgrade rule: carrying a counter is not itself
        grounds for refusal."""
        doc, jwks, pred = _chained({"seq": 7}, {"seq": 8})
        got = check_peer_receipt(doc, key_provider=jwks, predecessor=pred)
        assert got.accepted, got.reason

    def test_no_predecessor_means_no_downgrade_verdict(self) -> None:
        """With nothing to compare against, silence is not evidence."""
        doc = _signed()
        got = check_peer_receipt(doc, key_provider=_signed_jwks())
        assert got.rule != "seq_downgrade"


class TestChallenge:
    """A challenge the acceptor issued but the receipt does not answer proved
    nothing: 'verify it when present' alone would let a peer skip freshness."""

    def test_an_unanswered_challenge_is_refused(self) -> None:
        doc, jwks, pred = _chained({"seq": 7}, {"seq": 8})
        got = check_peer_receipt(
            doc, key_provider=jwks, predecessor=pred, challenge="chal-abc"
        )
        assert not got.accepted
        assert got.rule == "challenge", got.reason

    def test_the_wrong_challenge_is_refused(self) -> None:
        doc, jwks, pred = _chained({"seq": 7}, {"seq": 8, "challenge_nonce": "chal-WRONG"})
        got = check_peer_receipt(
            doc, key_provider=jwks, predecessor=pred, challenge="chal-abc"
        )
        assert not got.accepted
        assert got.rule == "challenge"
        assert got.failure_class == "invalid"

    def test_the_matching_challenge_is_admitted(self) -> None:
        doc, jwks, pred = _chained({"seq": 7}, {"seq": 8, "challenge_nonce": "chal-abc"})
        got = check_peer_receipt(
            doc, key_provider=jwks, predecessor=pred, challenge="chal-abc"
        )
        assert got.accepted, got.reason

    def test_an_unsolicited_challenge_answer_is_not_grounds_for_refusal(self) -> None:
        """A receipt may carry a nonce for a peer that issued one; an acceptor
        that issued none has nothing to compare and invents no mismatch."""
        doc, jwks, pred = _chained({"seq": 7}, {"seq": 8, "challenge_nonce": "chal-other"})
        got = check_peer_receipt(doc, key_provider=jwks, predecessor=pred)
        assert got.accepted, got.reason

    def test_no_issued_challenge_means_no_challenge_refusal(self) -> None:
        doc, jwks, pred = _chained({"seq": 7}, {"seq": 8})
        got = check_peer_receipt(doc, key_provider=jwks, predecessor=pred)
        assert got.rule != "challenge"


class TestRuleOrderIsDeterministic:
    def test_the_verifier_refusal_precedes_the_acceptor_rules(self) -> None:
        """A receipt that fails verification AND is expired must report the
        verifier, so the reason for the same inputs never depends on evaluation
        order."""
        doc, jwks, pred = _chained(
            {"seq": 7}, {"seq": 11, "expires_at": "2000-01-01T00:00:00Z"}
        )
        got = check_peer_receipt(doc, key_provider=jwks, predecessor=pred)
        assert not got.accepted
        assert got.rule == "verifier", got.reason
        assert got.first_failing_edge == "seq"

    @pytest.mark.parametrize("_run", range(3))
    def test_the_same_inputs_give_the_same_decision(self, _run: int) -> None:
        receipt, jwks, pred = _vec("asqav-18-seq-gap")
        first = check_peer_receipt(receipt, key_provider=jwks, predecessor=pred)
        again = check_peer_receipt(receipt, key_provider=jwks, predecessor=pred)
        assert first == again


class TestAsgiMiddleware:
    """The adapter that makes the decision deployable.

    Its own risk is not the verification - that is check_peer_receipt's, already
    gated above - but the plumbing around it: what happens when no receipt is
    presented at all, and whether a refusal actually stops the request.
    """

    def _run(self, mw, headers, path="/act"):
        """Run the middleware as ASGI does; return (status, body, reached)."""
        import asyncio

        reached: list[bool] = []
        sent: list[dict] = []

        async def app(scope, receive, send):
            reached.append(True)
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        mw.app = app
        scope = {"type": "http", "path": path, "headers": headers}

        async def receive():
            return {"type": "http.request", "body": b""}

        async def send(msg):
            sent.append(msg)

        asyncio.run(mw(scope, receive, send))
        status = next((m["status"] for m in sent if m["type"] == "http.response.start"), None)
        body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
        return status, body, bool(reached)

    def _mw(self, **kw):
        from asqav.acceptor import AcceptorMiddleware

        return AcceptorMiddleware(None, **kw)

    def test_a_request_with_no_receipt_is_refused(self) -> None:
        """Fails closed. An acceptor that admitted an unsigned request while
        refusing a badly-signed one would be worse than no middleware, because
        the cheapest bypass would be to send nothing."""
        status, body, reached = self._run(self._mw(), headers=[])
        assert status == 403
        assert not reached, "the request reached the app despite carrying no receipt"
        assert b"no peer receipt presented" in body

    def test_a_junk_receipt_header_is_refused(self) -> None:
        status, body, reached = self._run(
            self._mw(), headers=[(b"x-asqav-receipt", b"not-json-at-all")]
        )
        assert status == 403
        assert not reached

    def test_a_refused_receipt_never_reaches_the_app(self) -> None:
        doc, jwks, pred = _chained({"seq": 7}, {"seq": 11})
        mw = self._mw(key_provider=jwks, predecessor_for=lambda _r: pred)
        status, body, reached = self._run(
            mw, headers=[(b"x-asqav-receipt", json.dumps(doc).encode())]
        )
        assert status == 403
        assert not reached, "a receipt with a withheld-receipt gap reached the app"

    def test_an_admissible_receipt_reaches_the_app(self) -> None:
        """The control. Without it the middleware could refuse everything."""
        doc, jwks, pred = _chained({"seq": 7}, {"seq": 8})
        mw = self._mw(key_provider=jwks, predecessor_for=lambda _r: pred)
        status, _body, reached = self._run(
            mw, headers=[(b"x-asqav-receipt", json.dumps(doc).encode())]
        )
        assert reached, "an admissible receipt was refused"
        assert status == 200

    def test_a_base64_wrapped_receipt_is_accepted(self) -> None:
        doc, jwks, pred = _chained({"seq": 7}, {"seq": 8})
        mw = self._mw(key_provider=jwks, predecessor_for=lambda _r: pred)
        packed = base64.b64encode(json.dumps(doc).encode())
        _status, _body, reached = self._run(mw, headers=[(b"x-asqav-receipt", packed)])
        assert reached

    def test_a_non_http_scope_passes_through(self) -> None:
        """Lifespan/websocket scopes carry no receipt; passing them through is
        not a bypass because no inbound ACTION rides on them."""
        import asyncio

        reached: list[bool] = []

        async def app(scope, receive, send):
            reached.append(True)

        mw = self._mw()
        mw.app = app
        asyncio.run(mw({"type": "lifespan"}, None, None))
        assert reached

    def test_an_exempt_path_passes_through(self) -> None:
        mw = self._mw(exempt_paths=("/health",))
        _status, _body, reached = self._run(mw, headers=[], path="/health")
        assert reached

    def test_the_decision_is_handed_to_the_app(self) -> None:
        """A downstream handler can read why it was admitted rather
        than verifying a second time."""
        import asyncio

        doc, jwks, pred = _chained({"seq": 7}, {"seq": 8})
        seen: list[object] = []

        async def app(scope, receive, send):
            seen.append(scope["state"]["asqav_acceptor_decision"])
            await send({"type": "http.response.start", "status": 200, "headers": []})
            await send({"type": "http.response.body", "body": b"ok"})

        from asqav.acceptor import AcceptorMiddleware

        mw = AcceptorMiddleware(app, key_provider=jwks, predecessor_for=lambda _r: pred)
        scope = {
            "type": "http",
            "path": "/act",
            "headers": [(b"x-asqav-receipt", json.dumps(doc).encode())],
        }

        async def receive():
            return {"type": "http.request", "body": b""}

        async def send(_msg):
            return None

        asyncio.run(mw(scope, receive, send))
        assert seen and seen[0].accepted

    def test_an_out_of_domain_integer_in_the_header_is_refused_at_decode(self) -> None:
        """Criterion 686: 2**53+1 dies at the parse boundary, so the refusal
        carries the decode reason rather than a verifier verdict."""
        status, body, reached = self._run(
            self._mw(), headers=[(b"x-asqav-receipt", b'{"probe": 9007199254740993}')]
        )
        assert status == 403
        assert not reached
        assert b"peer receipt header is not a JSON object" in body


class TestDecodeReceipt:
    """The header decode routes through the strict parser (criterion 686).

    An out-of-domain integer must refuse at the boundary instead of arriving
    at the verifier rounded (TS) or exact-but-unchecked (PY).
    """

    def test_an_out_of_domain_integer_refuses(self) -> None:
        from asqav.acceptor import _decode_receipt

        assert _decode_receipt(b'{"probe": 9007199254740993}') is None

    def test_a_boundary_integer_still_decodes(self) -> None:
        """The control: 2**53-1 is inside the profile and must keep working."""
        from asqav.acceptor import _decode_receipt

        assert _decode_receipt(b'{"probe": 9007199254740991}') == {
            "probe": 9007199254740991
        }

    def test_an_out_of_domain_integer_refuses_base64_wrapped(self) -> None:
        from asqav.acceptor import _decode_receipt

        packed = base64.b64encode(b'{"probe": 9007199254740993}')
        assert _decode_receipt(packed) is None

    def test_a_boundary_integer_still_decodes_base64_wrapped(self) -> None:
        from asqav.acceptor import _decode_receipt

        packed = base64.b64encode(b'{"probe": 9007199254740991}')
        assert _decode_receipt(packed) == {"probe": 9007199254740991}

    def test_a_duplicate_member_refuses_through_the_same_arm(self) -> None:
        """DuplicateMemberError is a ValueError, so the kept except arm
        catches it exactly like the out-of-domain integer above."""
        from asqav.acceptor import _decode_receipt

        assert _decode_receipt(b'{"a": 1, "a": 2}') is None


def _raw_vec(name: str):
    """A corpus vector as (receipt, key_material|None), no jwks required."""
    d = _CORPUS / name
    receipt = json.loads((d / "receipt.json").read_text())
    key_material = None
    for fname in ("jwks.json", "did_map.json"):
        if (d / fname).exists():
            key_material = json.loads((d / fname).read_text())
    return receipt, key_material


class TestInbandSigningKeysAreRefused:
    """A receipt carrying its own key proves nothing about who issued it."""

    def test_did_key_receipt_the_verifier_accepts_is_refused(self) -> None:
        receipt, _ = _raw_vec("w3c-vc-08-didkey-happy-path")
        result = verify(receipt, ADAPTERS)
        assert result.verdict in (VERDICT_VERIFIED, VERDICT_VERIFIED_KEYED), result.verdict
        got = check_peer_receipt(receipt)
        assert not got.accepted
        assert got.rule == "verifier"
        assert got.first_failing_edge == "signing_key"
        assert got.failure_class == "unverifiable"

    def test_inline_signer_public_key_receipt_is_refused(self) -> None:
        receipt, _ = _raw_vec("authproof-01-genesis-real-sdk")
        result = verify(receipt, ADAPTERS)
        assert result.verdict in (VERDICT_VERIFIED, VERDICT_VERIFIED_KEYED), result.verdict
        got = check_peer_receipt(receipt)
        assert not got.accepted
        assert got.first_failing_edge == "signing_key"

    def test_jwks_verified_native_receipt_with_unrelated_key_metadata_is_admitted(self) -> None:
        doc, jwks, pred = _chained({"seq": 7}, {"seq": 8})
        doc["signerPublicKey"] = {"kty": "EC", "crv": "P-256", "x": "unused", "y": "unused"}
        doc["issuer"] = "did:key:z6MkmUnrelated"
        got = check_peer_receipt(doc, key_provider=jwks, predecessor=pred)
        assert got.accepted, got.reason


class TestNonNativeExpiryAxisRefusal:
    """Non-native expiry rides its own axis, which the verdict never folds."""

    def test_expired_w3c_receipt_is_refused_on_the_expiry_axis(self) -> None:
        receipt, did_map = _raw_vec("w3c-vc-06-expired")
        result = verify(receipt, ADAPTERS, key_provider=did_map)
        expiry = result.axis("expiry")
        assert result.verdict in (VERDICT_VERIFIED, VERDICT_VERIFIED_KEYED), result.verdict
        assert expiry is not None and expiry.result == "FAIL"
        got = check_peer_receipt(receipt, key_provider=did_map)
        assert not got.accepted
        assert got.rule == "expiry"
        assert got.first_failing_edge == "expiry"

    def test_native_receipt_expired_by_wall_time_but_valid_at_now_is_admitted(self) -> None:
        past = datetime.now(timezone.utc) - timedelta(days=1)
        stamp = past.isoformat().replace("+00:00", "Z")
        doc, jwks, pred = _chained({"seq": 7}, {"seq": 8, "expires_at": stamp})
        assert not check_peer_receipt(doc, key_provider=jwks, predecessor=pred).accepted
        got = check_peer_receipt(
            doc, key_provider=jwks, predecessor=pred, now=past - timedelta(hours=1)
        )
        assert got.accepted, got.reason

    def test_w3c_receipt_honors_now_on_both_sides_of_validity_window(self) -> None:
        receipt, did_map = _raw_vec("w3c-vc-01-didweb-happy-path")
        before = check_peer_receipt(
            receipt,
            key_provider=did_map,
            now=datetime(2026, 7, 31, 23, 59, 59, tzinfo=timezone.utc),
        )
        assert not before.accepted and before.rule == "expiry"
        inside = check_peer_receipt(
            receipt,
            key_provider=did_map,
            now=datetime(2026, 9, 1, 0, 0, 0, tzinfo=timezone.utc),
        )
        assert inside.accepted, inside.reason
        after = check_peer_receipt(
            receipt,
            key_provider=did_map,
            now=datetime(2027, 8, 1, 0, 0, 1, tzinfo=timezone.utc),
        )
        assert not after.accepted and after.rule == "expiry"


class TestChallengeAnswerType:
    def test_non_string_challenge_answer_is_refused(self) -> None:
        doc, jwks, pred = _chained({"seq": 7}, {"seq": 8, "challenge_nonce": 12345})
        got = check_peer_receipt(
            doc, key_provider=jwks, predecessor=pred, challenge=12345  # type: ignore[arg-type]
        )
        assert not got.accepted
        assert got.rule == "challenge"
        assert got.failure_class == "invalid"

    def test_numeric_issued_challenge_refuses_string_representation(self) -> None:
        doc, jwks, pred = _chained({"seq": 7}, {"seq": 8, "challenge_nonce": "12345"})
        got = check_peer_receipt(
            doc, key_provider=jwks, predecessor=pred, challenge=12345  # type: ignore[arg-type]
        )
        assert not got.accepted
        assert got.rule == "challenge"
        assert got.failure_class == "invalid"

    def test_non_ascii_challenge_uses_utf8_compare_digest(self, monkeypatch) -> None:
        import hmac

        calls: list[tuple[object, object]] = []
        real = hmac.compare_digest

        def spy(a, b):
            calls.append((a, b))
            return real(a, b)

        monkeypatch.setattr(hmac, "compare_digest", spy)
        challenge = "défi-héllo"
        doc, jwks, pred = _chained({"seq": 7}, {"seq": 8, "challenge_nonce": challenge})
        got = check_peer_receipt(
            doc, key_provider=jwks, predecessor=pred, challenge=challenge
        )
        assert got.accepted, got.reason
        assert calls == [(challenge.encode("utf-8"), challenge.encode("utf-8"))]
