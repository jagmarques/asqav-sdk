"""Session listing, audit exports and attestations."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from .._useragent import USER_AGENT
from . import _transport
from ._actions import _parse_signing_session
from ._agent import Agent
from ._agent_session import get_session_signatures
from ._errors import (
    APIError,
    AsqavError,
    AuthenticationError,
    RateLimitError,
    _connection_error,
    require_list,
)
from ._models import ExecutionEvidence, SigningSessionResponse, VerificationResponse
from ._sign_body import _digest_result_value
from ._verify import verify_signature

_ATTESTATION_ACTION_TYPE = "attestation:generate"

# --- List Signing Sessions ---


def list_sessions(
    status: str | None = None,
    agent_id: str | None = None,
    limit: int = 100,
) -> list[SigningSessionResponse]:
    """List signing sessions.

    Args:
        status: Filter by status (pending, approved, denied, expired).
        agent_id: Filter by agent ID.
        limit: Max results (default 100).

    Returns:
        List of SigningSessionResponse.
    """
    params = [f"limit={limit}"]
    if status:
        params.append(f"status={status}")
    if agent_id:
        params.append(f"agent_id={agent_id}")
    path = "/signing-groups/sessions?" + "&".join(params)
    data = _transport._get(path)
    return [_parse_signing_session(s) for s in require_list(data)]


def export_audit_json(
    start_date: str | None = None,
    end_date: str | None = None,
    agent_id: str | None = None,
) -> dict[str, Any]:
    """Export signed actions as JSON for audit trail export.

    Args:
        start_date: Filter by start date (ISO format).
        end_date: Filter by end date (ISO format).
        agent_id: Filter by agent ID.

    Returns:
        Dict with export data including signatures and verification URLs.
    """
    params = []
    if start_date:
        params.append(f"start_date={start_date}")
    if end_date:
        params.append(f"end_date={end_date}")
    if agent_id:
        params.append(f"agent_id={agent_id}")

    path = "/export/json"
    if params:
        path += "?" + "&".join(params)

    return _transport._get(path)


def export_audit_csv(
    start_date: str | None = None,
    end_date: str | None = None,
    agent_id: str | None = None,
) -> str:
    """Export signed actions as CSV for audit trail export.

    Args:
        start_date: Filter by start date (ISO format).
        end_date: Filter by end date (ISO format).
        agent_id: Filter by agent ID.

    Returns:
        CSV string with signed actions.
    """
    _transport._ensure_initialized()

    params = []
    if start_date:
        params.append(f"start_date={start_date}")
    if end_date:
        params.append(f"end_date={end_date}")
    if agent_id:
        params.append(f"agent_id={agent_id}")

    path = "/export/csv"
    if params:
        path += "?" + "&".join(params)

    if _transport._HTTPX_AVAILABLE and _transport._client:
        try:
            response = _transport._client.get(path)
        except _transport.httpx.RequestError as exc:
            url = _transport._join_url(_transport._api_base, path)
            raise _connection_error(url, exc) from exc
        _transport._handle_response(response)
        return response.text
    else:
        import urllib.error
        import urllib.request

        from .._http import open_no_redirect, require_secure_url

        url = _transport._join_url(_transport._api_base, path)
        require_secure_url(url)
        headers = {
            "Authorization": f"Bearer {_transport._api_key}",
            "User-Agent": USER_AGENT,
        }
        request = urllib.request.Request(url, headers=headers, method="GET")

        try:
            return open_no_redirect(request, timeout=30).decode("utf-8")
        except urllib.error.HTTPError as e:
            if e.code == 401:
                raise AuthenticationError("Invalid API key") from e
            elif e.code == 429:
                raise RateLimitError("Rate limit exceeded") from e
            else:
                raise APIError(str(e), e.code) from e
        except (urllib.error.URLError, OSError) as e:
            raise _connection_error(url, e) from e


# --- Trust Signal Export ---


def generate_attestation(
    agent_id: str,
    session_id: str | None = None,
    format: str = "json",
) -> dict[str, Any]:
    """Generate a portable attestation document proving an agent's governance status.

    The attestation includes: agent identity, algorithm, signed action count,
    session summary, verification URLs, and the agent's public key for
    independent verification.

    Args:
        agent_id: The agent to generate an attestation for.
        session_id: Optional session to include signature details from.
        format: Output format. Only "json" is supported.

    Returns:
        Dict containing the attestation document with an embedded signature
        and attestation hash for independent verification.

    Example:
        attestation = asqav.generate_attestation("agt_abc123")
        print(attestation["attestation_hash"])

        # With session details
        attestation = asqav.generate_attestation(
            "agt_abc123",
            session_id="sess_xyz",
        )
    """
    from datetime import datetime, timezone

    agent = Agent.get(agent_id)

    # Build signature list from session if provided
    signatures_list: list[dict[str, Any]] = []
    if session_id:
        session_sigs = get_session_signatures(session_id)
        signatures_list = [
            {
                "signature_id": sig.signature_id,
                "action_type": sig.action_type,
                "signed_at": sig.signed_at,
                "verification_url": sig.verification_url,
            }
            for sig in session_sigs
        ]

    # Build the attestation document content (before hashing)
    doc_content: dict[str, Any] = {
        "agent_id": agent.agent_id,
        "agent_name": agent.name,
        "algorithm": agent.algorithm,
        "public_key": agent.public_key,
        "total_signatures": len(signatures_list),
        "session_id": session_id,
        "signatures": signatures_list,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "format_version": "1.0",
    }

    # Hash the document content for tamper detection
    attestation_hash = _attestation_hash_of(doc_content)
    doc_content["attestation_hash"] = attestation_hash

    # Sign the attestation itself using the agent
    sig_result = agent.sign(
        _ATTESTATION_ACTION_TYPE,
        {
            "attestation_hash": attestation_hash,
            "agent_id": agent_id,
            "session_id": session_id,
            "format": format,
        },
        result=dict(doc_content),
    )

    doc_content["attestation_signature"] = {
        "signature": sig_result.signature,
        "signature_id": sig_result.signature_id,
        "verification_url": sig_result.verification_url,
    }

    return doc_content


def verify_attestation(attestation: dict[str, Any]) -> dict[str, Any]:
    """Verify a generated attestation document.

    Checks that the signature in the document covers the whole document, and
    verifies each signature in the document's signature list.

    ``valid`` alone does not prove which agent signed. The document names an
    agent, but the public verify answer hides the signer, so anyone can sign a
    document that names your agent. ``agent_confirmed`` is True only when the
    API names the signer and it is the agent in the document.

    Args:
        attestation: The attestation dict returned by generate_attestation().

    Returns:
        Dict with verification results:
            - valid: Whether the signature is valid and covers this document.
            - agent_confirmed: Whether the API names the document's agent as
              the signer. False when the API hides the signer.
            - signatures_checked: Number of signatures verified.
            - all_valid: Whether the non-empty signature list passed verification.

    Example:
        attestation = asqav.generate_attestation("agt_abc123", session_id="sess_xyz")
        result = asqav.verify_attestation(attestation)
        if result["valid"] and result["all_valid"]:
            print("Signed and unchanged")
        if not result["agent_confirmed"]:
            print("The signer's identity is not proven")
    """
    answer = _attestation_answer(attestation)
    listed = attestation.get("signatures")
    signatures = listed if isinstance(listed, list) else []
    ids = [sig.get("signature_id") if isinstance(sig, dict) else None for sig in signatures]
    usable = [sig_id for sig_id in ids if _usable_id(sig_id)]
    verified = [_verified_answer(sig_id) is not None for sig_id in usable]
    return {
        "valid": answer is not None,
        "agent_confirmed": answer is not None and _names_agent(answer.agent_id),
        "signatures_checked": len(usable),
        "all_valid": bool(ids) and len(usable) == len(ids) and all(verified),
    }


def _attestation_hash_of(content: dict[str, Any]) -> str:
    content_bytes = json.dumps(content, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(content_bytes).hexdigest()


def _usable_id(sig_id: Any) -> bool:
    try:
        _transport._segment(sig_id)
    except ValueError:
        return False
    return isinstance(sig_id, str)


def _names_agent(agent_id: Any) -> bool:
    return isinstance(agent_id, str) and agent_id != ""


def _verified_answer(sig_id: str) -> VerificationResponse | None:
    """The /verify answer when it says the signature is verified."""
    try:
        answer = verify_signature(sig_id)
    except AsqavError:
        return None
    return answer if answer.verified is True else None


def _evidence_covers(evidence: ExecutionEvidence | None, digest: str) -> bool:
    return (
        evidence is not None
        and evidence.present
        and not evidence.none_by_design
        and evidence.result_digest == digest
    )


def _wire_sig(signature: Any) -> str | None:
    """One text form of a signature, None when there is none.

    Compliance mode answers an object, /verify a string, and receipts older
    than September 2026 may be padded.
    """
    text = signature.get("sig") if isinstance(signature, dict) else signature
    if not isinstance(text, str) or not text:
        return None
    return text.replace("+", "-").replace("/", "_").rstrip("=")


def _attestation_answer(attestation: dict[str, Any]) -> VerificationResponse | None:
    """The /verify answer when its signature covers this document, else None."""
    embedded = attestation.get("attestation_signature")
    if not isinstance(embedded, dict) or not _usable_id(embedded.get("signature_id")):
        return None
    signed = {k: v for k, v in attestation.items() if k != "attestation_signature"}
    content = {k: v for k, v in signed.items() if k != "attestation_hash"}
    if signed.get("attestation_hash") != _attestation_hash_of(content):
        return None
    try:
        document_digest = _digest_result_value(signed)
    except AsqavError:
        return None
    answer = _verified_answer(embedded["signature_id"])
    if answer is None:
        return None
    wire_sig = _wire_sig(embedded.get("signature"))
    # The public answer hides the agent, a named one must be the document's
    covered = (
        answer.action_type == _ATTESTATION_ACTION_TYPE
        and answer.agent_id in (None, attestation.get("agent_id"))
        and wire_sig is not None
        and _wire_sig(answer.signature) == wire_sig
        and _evidence_covers(answer.execution_evidence, document_digest)
    )
    return answer if covered else None
