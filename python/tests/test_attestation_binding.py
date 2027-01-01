"""verify_attestation binds the whole document to what the cloud signed."""

from __future__ import annotations

import hashlib
import json
from typing import Any

import pytest

from asqav import client
from asqav.client import _transport, _verify
from asqav.client._sign_body import _digest_result_value
from tests._security_helpers import HTTP_BASE, HTTPS_BASE, caught

AGENT = "agt_att"
SESSION = "sess_att"
SIGNATURE = "c2ln-bmF0_dXJl"
MODES = [("hash-only", False), ("full-payload", True), ("full-payload", False)]
MODE_IDS = ["hash row", "payload row", "row without stored payload"]
MEMBER_ASKED = f"{HTTPS_BASE}/verify/sig_member"
BOTH_ASKED = [f"{HTTPS_BASE}/verify/sig_att", MEMBER_ASKED]


class Cloud:
    """Signs what the SDK sends and answers /verify as the live API does."""

    def __init__(self, stores_payload: bool) -> None:
        self.stores_payload = stores_payload
        self.body: dict[str, Any] = {}
        self.attested: dict[str, Any] = {}
        self.listed = ["sig_member"]
        self.changes: dict[str, dict[str, Any]] = {}
        self.asked: list[str] = []

    def get(self, path: str) -> Any:
        if path == f"/agents/{AGENT}":
            return {
                "agent_id": AGENT, "name": "att-agent", "public_key": "pk_att", "key_id": "kid",
                "algorithm": "ML-DSA-65", "capabilities": [], "created_at": 1700000000.0,
            }
        assert path == f"/sessions/{SESSION}/signatures"
        return [
            {
                "signature_id": sig_id, "agent_id": AGENT, "action_id": "act_1",
                "action_type": "api:call", "payload": None, "algorithm": "ML-DSA-65",
                "signed_at": 1700000000.5, "signature_preview": "c2ln",
                "verification_url": f"https://verify.test/{sig_id}",
            }
            for sig_id in self.listed
        ]

    def post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        assert path == f"/agents/{AGENT}/sign"
        self.body = body
        answer = {
            "signature": {"alg": "ML-DSA-65", "kid": "iss_1", "sig": SIGNATURE},
            "signature_id": "sig_att", "action_id": "act_2", "timestamp": 1700000001.0,
            "verification_url": "https://verify.test/sig_att", "compliance_mode": True,
        }
        self.attested = self.row("sig_att", body["action_type"])
        self.attested["execution_evidence"] = {
            "present": True, "label": "digest_present", "result_digest": body["result_digest"],
            "result_bound": False, "none_by_design": False,
        }
        if "hash" in body:
            self.attested["payload"] = {"mode": "hash", "hash": body["hash"]}
        elif self.stores_payload:
            self.attested["payload"] = body["context"]
        return answer

    @staticmethod
    def row(sig_id: str, action_type: str) -> dict[str, Any]:
        return {
            "signature_id": sig_id, "agent_id": None, "agent_name": "att-agent",
            "action_id": None, "action_type": action_type, "payload": None,
            "signature": SIGNATURE, "algorithm": "ML-DSA-65",
            "signed_at": "2027-01-01T00:00:00Z", "verified": True,
            "verification_url": f"https://verify.test/{sig_id}",
        }

    def verify(self, url: str) -> dict[str, Any]:
        sig_id = url.rsplit("/", 1)[1]
        self.asked.append(url)
        row = self.attested if sig_id == "sig_att" else self.row(sig_id, "api:call")
        return {**row, **self.changes.get(sig_id, {})}


def _use(monkeypatch: pytest.MonkeyPatch, mode: str, stores_payload: bool) -> Cloud:
    cloud = Cloud(stores_payload)
    monkeypatch.setattr(_transport, "_api_base", HTTPS_BASE)
    monkeypatch.setattr(_transport, "_mode", mode)
    monkeypatch.setattr(_transport, "_get", cloud.get)
    monkeypatch.setattr(_transport, "_post", cloud.post)
    monkeypatch.setattr(_verify, "_fetch_verification", cloud.verify)
    return cloud


@pytest.fixture
def cloud(monkeypatch: pytest.MonkeyPatch) -> Cloud:
    return _use(monkeypatch, "hash-only", stores_payload=False)


def _generate() -> dict[str, Any]:
    """A document as a holder gets it, after one trip through JSON."""
    return json.loads(json.dumps(client.generate_attestation(AGENT, session_id=SESSION)))


def _rehash(document: dict[str, Any]) -> None:
    content = {
        key: value
        for key, value in document.items()
        if key not in ("attestation_hash", "attestation_signature")
    }
    text = json.dumps(content, sort_keys=True, separators=(",", ":"))
    document["attestation_hash"] = hashlib.sha256(text.encode()).hexdigest()


def _sign_again(cloud: Cloud, document: dict[str, Any]) -> None:
    """Let the cloud cover the changed document as if it had signed it."""
    _rehash(document)
    signed = {key: value for key, value in document.items() if key != "attestation_signature"}
    cloud.attested["execution_evidence"]["result_digest"] = _digest_result_value(signed)


@pytest.mark.parametrize(("mode", "stores_payload"), MODES, ids=MODE_IDS)
def test_a_genuine_document_is_valid_and_a_changed_one_is_not(
    monkeypatch, mode: str, stores_payload: bool
) -> None:
    cloud = _use(monkeypatch, mode, stores_payload)
    document = _generate()
    assert ("context" in cloud.body) is (mode == "full-payload")
    assert client.verify_attestation(document) == {
        "valid": True, "agent_confirmed": False, "signatures_checked": 1, "all_valid": True,
    }
    document["agent_name"] = "forged-agent"
    _rehash(document)
    assert client.verify_attestation(document)["valid"] is False


def test_the_cloud_replaces_an_inherited_api_base(monkeypatch) -> None:
    monkeypatch.setattr(_transport, "_api_base", HTTP_BASE)
    _use(monkeypatch, "hash-only", stores_payload=False)
    results: list[dict[str, Any]] = []
    error = caught(lambda: results.append(client.verify_attestation(_generate())))
    assert error is None and results[0]["valid"] is True


@pytest.mark.parametrize(
    ("signer", "valid", "confirmed"),
    [(AGENT, True, True), (None, True, False), ("agt_other", False, False)],
    ids=["the same agent", "hidden", "another agent"],
)
def test_agent_confirmed_needs_the_api_to_name_the_agent(
    cloud: Cloud, signer: str | None, valid: bool, confirmed: bool
) -> None:
    document = _generate()
    cloud.attested["agent_id"] = signer
    result = client.verify_attestation(document)
    assert (result["valid"], result.get("agent_confirmed")) == (valid, confirmed)


@pytest.mark.parametrize(
    ("agent_id", "confirmed"), [("", False), (7, False), (AGENT, True)], ids=repr
)
def test_only_a_usable_agent_id_confirms_the_agent(
    cloud: Cloud, agent_id: Any, confirmed: bool
) -> None:
    document = _generate()
    document["agent_id"] = agent_id
    _sign_again(cloud, document)
    cloud.attested["agent_id"] = agent_id
    assert client.verify_attestation(document)["agent_confirmed"] is confirmed


@pytest.mark.parametrize("named", ["sig_other", "", "sig_att"], ids=repr)
def test_an_answer_for_another_signature_proves_no_document(cloud: Cloud, named: str) -> None:
    document = _generate()
    cloud.changes["sig_att"] = {"signature_id": named}
    assert client.verify_attestation(document)["valid"] is (named == "sig_att")


@pytest.mark.parametrize("named", ["sig_other", "", "sig_member"], ids=repr)
def test_an_answer_for_another_signature_verifies_no_member(cloud: Cloud, named: str) -> None:
    document = _generate()
    cloud.changes["sig_member"] = {"signature_id": named}
    result = client.verify_attestation(document)
    assert (result["valid"], result["signatures_checked"]) == (True, 1)
    assert result["all_valid"] is (named == "sig_member")


def test_a_member_the_api_does_not_verify_is_not_all_valid(cloud: Cloud) -> None:
    document = _generate()
    cloud.changes["sig_member"] = {"verified": False}
    result = client.verify_attestation(document)
    assert (result["valid"], result["signatures_checked"], result["all_valid"]) == (True, 1, False)
    assert cloud.asked == BOTH_ASKED


@pytest.mark.parametrize("denial", [{"present": False}, {"none_by_design": True}], ids=str)
def test_evidence_that_denies_a_result_covers_no_document(
    cloud: Cloud, denial: dict[str, bool]
) -> None:
    document = _generate()
    cloud.attested["execution_evidence"].update(denial)
    assert client.verify_attestation(document)["valid"] is False


@pytest.mark.parametrize(
    "change",
    [
        {"verified": False},
        {"action_type": "api:call"},
        {"signature": "b3RoZXI"},
        {"execution_evidence": None},
        {"execution_evidence": {"present": False, "label": "absent", "result_digest": None}},
    ],
    ids=["unverified", "other action", "other signature", "no evidence", "no result digest"],
)
def test_an_answer_that_does_not_cover_the_document_is_refused(
    cloud: Cloud, change: dict[str, Any]
) -> None:
    document = _generate()
    assert client.verify_attestation(document)["valid"] is True
    cloud.attested.update(change)
    assert client.verify_attestation(document)["valid"] is False


@pytest.mark.parametrize("named", ["sig_att", "sig_member"])
def test_a_changed_document_is_refused_with_any_real_signature_id(
    cloud: Cloud, named: str
) -> None:
    document = _generate()
    document["agent_name"] = "forged-agent"
    document["attestation_signature"]["signature_id"] = named
    _rehash(document)
    assert client.verify_attestation(document)["valid"] is False


def test_another_embedded_signature_is_refused(cloud: Cloud) -> None:
    document = _generate()
    document["attestation_signature"]["signature"]["sig"] = "b3RoZXI"
    assert client.verify_attestation(document)["valid"] is False


@pytest.mark.parametrize("embedded", ["c2ln+bmF0/dXJl", "c2ln-bmF0_dXJl=="])
def test_the_other_text_forms_of_the_signature_still_match(cloud: Cloud, embedded: str) -> None:
    document = _generate()
    document["attestation_signature"]["signature"] = embedded
    assert client.verify_attestation(document)["valid"] is True
    document["attestation_signature"]["signature"] = "d" + embedded[1:]
    assert client.verify_attestation(document)["valid"] is False


def test_the_embedded_verification_url_is_not_covered(cloud: Cloud) -> None:
    document = _generate()
    document["attestation_signature"]["verification_url"] = "https://other.test/sig_att"
    assert client.verify_attestation(document)["valid"] is True
    assert cloud.asked == BOTH_ASKED


UNUSABLE_IDS = [".", "..", "", None, 7]


@pytest.mark.parametrize("sig_id", UNUSABLE_IDS)
def test_an_unusable_document_id_is_invalid_and_never_fetched(cloud: Cloud, sig_id: Any) -> None:
    document = _generate()
    document["attestation_signature"]["signature_id"] = sig_id
    results: list[dict[str, Any]] = []
    error = caught(lambda: results.append(client.verify_attestation(document)))
    assert error is None
    assert (results[0]["valid"], results[0]["signatures_checked"]) == (False, 1)
    assert cloud.asked == [MEMBER_ASKED]


@pytest.mark.parametrize("sig_id", UNUSABLE_IDS)
def test_an_unusable_member_id_is_a_failed_check_not_an_error(cloud: Cloud, sig_id: Any) -> None:
    document = _generate()
    document["signatures"].append({"signature_id": sig_id})
    _sign_again(cloud, document)
    results: list[dict[str, Any]] = []
    error = caught(lambda: results.append(client.verify_attestation(document)))
    assert error is None
    assert (results[0]["valid"], results[0]["all_valid"]) == (True, False)
    assert results[0]["signatures_checked"] == 1
    assert cloud.asked == BOTH_ASKED


def test_text_that_cannot_be_signed_is_not_valid(cloud: Cloud) -> None:
    document = _generate()
    document["agent_name"] = "\ud800"
    _rehash(document)
    results: list[dict[str, Any]] = []
    error = caught(lambda: results.append(client.verify_attestation(document)))
    assert error is None and results[0]["valid"] is False


def test_an_empty_signature_list_is_not_all_valid(cloud: Cloud) -> None:
    cloud.listed = []
    result = client.verify_attestation(_generate())
    assert (result["valid"], result["signatures_checked"], result["all_valid"]) == (True, 0, False)
