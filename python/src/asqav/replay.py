"""Audit trail replay: reconstruct and verify what an agent did step by step.

Chain link is ``previousReceiptHash = sha256(JCS(predecessor compliance payload))``
over the inner payload bytes only (matches the cloud's on-chain digest); first
record uses ``FIRST_RECEIPT_SEED = "0" * 64``.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from ._jcs import canonical_json
from .client import SignedActionResponse, get_session_signatures
from .compliance import ComplianceBundle

#: Seed planted as `previousReceiptHash` on a chain's first record.
FIRST_RECEIPT_SEED: str = "0" * 64


def _payload_bytes_for_chain(envelope: dict[str, Any]) -> bytes:
    """Return the canonical JSON bytes the cloud hashes for the chain link.

    Extracts ``envelope["payload"]`` when bundle-shaped (``signature`` /
    ``anchors`` sibling present), else hashes the dict as-is.
    """
    inner = envelope.get("payload")
    if isinstance(inner, dict) and ("signature" in envelope or "anchors" in envelope):
        return canonical_json(inner)
    return canonical_json(envelope)


    # SHA-256 of the cloud's chain input for one envelope.
def _chain_hash_for_envelope(envelope: dict[str, Any]) -> str:
    return hashlib.sha256(_payload_bytes_for_chain(envelope)).hexdigest()


def _canonical_hash(value: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def _hash_or_none(derive: Callable[..., str], *args: Any) -> str | None:
    """``derive(*args)``, or None when the record has no canonical form."""
    try:
        return derive(*args)
    except (AttributeError, TypeError, ValueError, RecursionError):
        return None


def _chain_error(index: int, own_hash: str | None) -> str | None:
    if own_hash is not None:
        return None
    return f"record {index} has no canonical form, so its hash and the link to it cannot be checked"


    # Single step in an audit trail replay.
@dataclass
class ReplayStep:

    index: int
    action_type: str
    context: dict[str, Any] | None
    timestamp: float
    signature_id: str
    verification_url: str
    chain_valid: bool
    explanation: str
    # Predecessor's chain hash; verify_chain recomputes and compares.
    prev_chain_hash: str | None = None
    # Full signed envelope bytes; verify_chain hashes them byte-for-byte.
    signed_envelope: dict[str, Any] | None = None
    # Set when the record cannot be hashed; it and its successor are invalid.
    chain_error: str | None = None


    # Complete audit trail timeline for a session.
@dataclass
class ReplayTimeline:

    agent_id: str
    session_id: str
    steps: list[ReplayStep] = field(default_factory=list)
    chain_integrity: bool = True
    # True only when every compliance-mode step verified from its envelope.
    compliance_chain_valid: bool = True
    start_time: float | None = None
    end_time: float | None = None
    total_actions: int = 0

        # Serialize timeline to a plain dictionary.
    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "session_id": self.session_id,
            "steps": [
                {
                    "index": s.index,
                    "action_type": s.action_type,
                    "context": s.context,
                    "timestamp": s.timestamp,
                    "signature_id": s.signature_id,
                    "verification_url": s.verification_url,
                    "chain_valid": s.chain_valid,
                    "explanation": s.explanation,
                    "prev_chain_hash": s.prev_chain_hash,
                    "signed_envelope": s.signed_envelope,
                    **({"chain_error": s.chain_error} if s.chain_error else {}),
                }
                for s in self.steps
            ],
            "chain_integrity": self.chain_integrity,
            "compliance_chain_valid": self.compliance_chain_valid,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "total_actions": self.total_actions,
        }

        # Serialize timeline to a JSON string.
    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

        # Write timeline JSON to a file.
    def to_file(self, path: str) -> None:
        with open(path, "w") as f:
            f.write(self.to_json())

        # Human-readable multi-line summary of the timeline.
    def summary(self) -> str:
        lines = [
            "Audit Trail Replay",
            f"  Agent: {self.agent_id}",
            f"  Session: {self.session_id}",
            f"  Actions: {self.total_actions}",
            f"  Chain integrity: {'PASS' if self.chain_integrity else 'FAIL'}",
        ]

        if self.start_time is not None:
            start_dt = datetime.fromtimestamp(self.start_time, tz=timezone.utc)
            lines.append(f"  Start: {start_dt.isoformat()}")
        if self.end_time is not None:
            end_dt = datetime.fromtimestamp(self.end_time, tz=timezone.utc)
            lines.append(f"  End: {end_dt.isoformat()}")

        if self.steps:
            lines.append("")
            lines.append("  Steps:")
            for step in self.steps:
                chain_mark = "ok" if step.chain_valid else "BROKEN"
                lines.append(
                    f"    [{step.index}] {step.explanation} "
                    f"(chain: {chain_mark})"
                )

        return "\n".join(lines)

    def verify_chain(self) -> bool:
        """Compare each step's ``prev_chain_hash`` with its predecessor's hash.
        A step without ``signed_envelope`` drops ``compliance_chain_valid``."""
        if not self.steps:
            self.chain_integrity = True
            self.compliance_chain_valid = True
            return True

        prev_hash: str | None = FIRST_RECEIPT_SEED
        all_valid = True
        compliance_valid = True

        for step in self.steps:
            envelope = getattr(step, "signed_envelope", None)
            if envelope is not None:
                own_hash = _hash_or_none(_chain_hash_for_envelope, envelope)
            else:
                compliance_valid = False
                own_hash = _hash_or_none(_step_chain_hash, step, prev_hash)

            stored = getattr(step, "prev_chain_hash", None)
            linked = step.index == 0 or (stored is not None and stored == prev_hash)
            step.chain_error = _chain_error(step.index, own_hash)
            step.chain_valid = linked and own_hash is not None
            all_valid = all_valid and step.chain_valid
            prev_hash = own_hash

        self.chain_integrity = all_valid
        self.compliance_chain_valid = bool(compliance_valid and all_valid)
        return all_valid


def _step_chain_hash(step: ReplayStep, prev_hash: str | None) -> str:
    """Compute the synthetic chain hash a step contributes when no envelope is attached.

    Internal-consistency only; callers needing byte-level integrity MUST attach
    ``signed_envelope``.
    """
    envelope = {
        "signature_id": step.signature_id,
        "action_type": step.action_type,
        "context": step.context,
        "timestamp": step.timestamp,
        "previousReceiptHash": prev_hash,
    }
    return _canonical_hash(envelope)


def _verify_hash_chain(signatures: list[dict]) -> list[bool]:
    """Check each signature chains to the previous via SHA-256.

    Returns a per-entry boolean; missing link fields are treated as unverifiable.
    Byte-level integrity against the cloud requires the ``signed_envelope`` path
    on :meth:`ReplayTimeline.verify_chain`.
    """
    if not signatures:
        return []

    results: list[bool] = []
    prev_hash: str | None = FIRST_RECEIPT_SEED

    for idx, sig in enumerate(signatures):
        stored = sig.get("previousReceiptHash")
        if stored is None:
            stored = sig.get("previous_receipt_hash")
        if idx == 0:
            link_valid = True
        elif stored is None:
            link_valid = False
        else:
            link_valid = str(stored) == prev_hash

        envelope = {
            "signature_id": sig.get("signature_id", ""),
            "action_type": sig.get("action_type", ""),
            "context": sig.get("payload"),
            "timestamp": sig.get("signed_at", sig.get("timestamp", 0)),
            "previousReceiptHash": prev_hash,
        }
        prev_hash = _hash_or_none(_canonical_hash, envelope)
        results.append(link_valid and prev_hash is not None)

    return results


    # Generate a human-readable description for a replay step.
def _build_explanation(action_type: str, context: dict[str, Any] | None) -> str:
    parts = action_type.split(":")

    if len(parts) == 2:
        category, detail = parts
        verb_map = {
            "api": f"Called {detail} API",
            "tool": f"Used tool {detail}",
            "data": f"Accessed data source {detail}",
            "file": f"Operated on file {detail}",
            "db": f"Queried database {detail}",
            "auth": f"Authentication event {detail}",
            "model": f"Invoked model {detail}",
            "webhook": f"Triggered webhook {detail}",
        }
        base = verb_map.get(category, f"{category} - {detail}")
    else:
        base = action_type

    if context:
        if "model" in context:
            base += f" (model: {context['model']})"
        elif "endpoint" in context:
            base += f" (endpoint: {context['endpoint']})"
        elif "target" in context:
            base += f" (target: {context['target']})"

    return base


    # Fetch signatures for a session and reconstruct a :class:`ReplayTimeline`.
def replay(agent_id: str, session_id: str) -> ReplayTimeline:
    raw_sigs = get_session_signatures(session_id)
    return _build_timeline(agent_id, session_id, raw_sigs)


    # Rebuild a :class:`ReplayTimeline` from a :class:`ComplianceBundle`.
def replay_from_bundle(bundle: ComplianceBundle) -> ReplayTimeline:
    agent_id = ""
    session_id = ""
    if bundle.receipts:
        first = bundle.receipts[0]
        agent_id = first.get("agent_id", "")
        session_id = first.get("session_id", "bundle")

    if not session_id:
        session_id = "bundle"

    fake_sigs = []
    envelopes: list[dict[str, Any] | None] = []
    for r in bundle.receipts:
        fake_sigs.append(
            SignedActionResponse(
                signature_id=r.get("signature_id", ""),
                agent_id=r.get("agent_id", agent_id),
                action_id=r.get("action_id", ""),
                action_type=r.get("action_type", "unknown"),
                payload=r.get("payload"),
                algorithm=r.get("algorithm", ""),
                signed_at=r.get("signed_at", r.get("timestamp", 0)),
                signature_preview=r.get("signature_preview", ""),
                verification_url=r.get("verification_url", ""),
            )
        )
        envelopes.append(r.get("signed_envelope"))

    return _build_timeline(
        agent_id, session_id, fake_sigs, signed_envelopes=envelopes,
    )


    # Shared logic to build a ReplayTimeline from a list of signatures.
def _build_timeline(
    agent_id: str,
    session_id: str,
    signatures: list[SignedActionResponse],
    *,
    signed_envelopes: list[dict[str, Any] | None] | None = None,
) -> ReplayTimeline:
    indexed = list(enumerate(signatures))
    indexed.sort(key=lambda pair: pair[1].signed_at)
    sorted_sigs = [s for _, s in indexed]
    sorted_envelopes: list[dict[str, Any] | None] = []
    if signed_envelopes is not None:
        sorted_envelopes = [
            signed_envelopes[orig_idx] if orig_idx < len(signed_envelopes) else None
            for orig_idx, _ in indexed
        ]
    else:
        sorted_envelopes = [None] * len(sorted_sigs)

    chain_hashes: list[str | None] = []
    prev_hash: str | None = FIRST_RECEIPT_SEED
    for sig, env in zip(sorted_sigs, sorted_envelopes):
        if env is not None:
            prev_hash = _hash_or_none(_chain_hash_for_envelope, env)
        else:
            envelope = {
                "signature_id": sig.signature_id,
                "action_type": sig.action_type,
                "context": sig.payload,
                "timestamp": sig.signed_at,
                "previousReceiptHash": prev_hash,
            }
            prev_hash = _hash_or_none(_canonical_hash, envelope)
        chain_hashes.append(prev_hash)

    # Freshly built: a step is valid unless it or its predecessor has no hash;
    # verify_chain() catches tampering.
    steps: list[ReplayStep] = []
    for i, sig in enumerate(sorted_sigs):
        explanation = _build_explanation(sig.action_type, sig.payload)
        prev_chain_hash = chain_hashes[i - 1] if i > 0 else None
        env = sorted_envelopes[i]
        steps.append(
            ReplayStep(
                index=i,
                action_type=sig.action_type,
                context=sig.payload,
                timestamp=sig.signed_at,
                signature_id=sig.signature_id,
                verification_url=sig.verification_url,
                chain_valid=None not in chain_hashes[max(i - 1, 0) : i + 1],
                explanation=explanation,
                prev_chain_hash=prev_chain_hash,
                signed_envelope=env,
                chain_error=_chain_error(i, chain_hashes[i]),
            )
        )

    start_time = sorted_sigs[0].signed_at if sorted_sigs else None
    end_time = sorted_sigs[-1].signed_at if sorted_sigs else None
    chain_integrity = None not in chain_hashes
    compliance_chain_valid = (
        chain_integrity
        and all(env is not None for env in sorted_envelopes)
        and len(sorted_envelopes) == len(sorted_sigs)
    )

    return ReplayTimeline(
        agent_id=agent_id,
        session_id=session_id,
        steps=steps,
        chain_integrity=chain_integrity,
        compliance_chain_valid=compliance_chain_valid,
        start_time=start_time,
        end_time=end_time,
        total_actions=len(steps),
    )
