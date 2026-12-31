"""Agent sessions, status changes, preflight and scope tokens."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..scope import ScopeToken

from .._sdk_constants import BLOCK_POLICY_ACTIONS, POLICY_ACTIONS
from .._sql_match import matches_pattern as _matches_pattern
from ..patterns import resolve_pattern
from . import _transport
from ._common import _parse_timestamp
from ._errors import AsqavError, _wrong_shape, require_bool, require_field, require_list
from ._models import CertificateResponse, PreflightResult, SessionResponse, SignedActionResponse


def _blocking_policies(policies: list[Any], action_type: str) -> list[Any]:
    """Names of active policies that block; a malformed row raises."""
    names = []
    for row in policies:
        active = require_bool(row, "is_active")
        pattern = require_field(row, "action_pattern")
        action = require_field(row, "action")
        if not isinstance(pattern, str) or not pattern.strip() or action not in POLICY_ACTIONS:
            raise _wrong_shape("policy without a usable action_pattern or action")
        if active and action in BLOCK_POLICY_ACTIONS and _matches_pattern(pattern, action_type):
            names.append(row.get("name", "unknown"))
    return names


class _AgentSession:
    def start_session(self) -> SessionResponse:
        """Start a new session.

        Returns:
            SessionResponse with session details.
        """
        data = _transport._post("/sessions/", {"agent_id": self.agent_id})

        self._session_id = require_field(data, "session_id")

        return SessionResponse(
            session_id=require_field(data, "session_id"),
            agent_id=require_field(data, "agent_id"),
            status=require_field(data, "status"),
            started_at=require_field(data, "started_at"),
        )

    def end_session(self, status: str = "completed") -> SessionResponse:
        """End the current session.

        Args:
            status: Final status (completed, error, timeout).

        Returns:
            SessionResponse with final details.
        """
        if not self._session_id:
            raise AsqavError("No active session")

        data = _transport._patch(
            f"/sessions/{_transport._segment(self._session_id)}",
            {"status": status},
        )

        session_id = self._session_id
        self._session_id = None

        return SessionResponse(
            session_id=session_id,
            agent_id=require_field(data, "agent_id"),
            status=require_field(data, "status"),
            started_at=require_field(data, "started_at"),
            ended_at=data.get("ended_at"),
        )

    def get_session_signatures(self) -> list[SignedActionResponse]:
        """Get signed actions for the current session.

        Returns:
            List of SignedActionResponse with signature details.
        """
        if not self._session_id:
            raise AsqavError("No active session")

        return get_session_signatures(self._session_id)

    def revoke(self, reason: str = "manual") -> None:
        """Revoke this agent's credentials permanently.

        Revocation propagates globally across the asqav network.
        Use suspend() for temporary disable that can be reversed.

        Args:
            reason: Reason for revocation.
        """
        _transport._post(
            f"/agents/{_transport._segment(self.agent_id)}/revoke",
            {"reason": reason},
        )

    def suspend(
        self,
        reason: str = "manual",
        note: str | None = None,
    ) -> dict[str, Any]:
        """Temporarily suspend this agent.

        Suspended agents cannot sign, issue tokens, or delegate.
        Use unsuspend() to restore access. For permanent revocation,
        use revoke() instead.

        Args:
            reason: Reason for suspension (investigation, maintenance,
                    policy_violation, manual, anomaly_detected).
            note: Optional note about the suspension.

        Returns:
            Dict with suspension details.
        """
        payload: dict[str, Any] = {"reason": reason}
        if note:
            payload["note"] = note
        return _transport._post(f"/agents/{_transport._segment(self.agent_id)}/suspend", payload)

        # Remove suspension from this agent.
    def unsuspend(self) -> dict[str, Any]:
        return _transport._post(f"/agents/{_transport._segment(self.agent_id)}/unsuspend", {})

        # Permanently retire this agent (keys archived, no further activity).
    def decommission(self, reason: str = "manual") -> dict[str, Any]:
        return _transport._post(
            f"/agents/{_transport._segment(self.agent_id)}/decommission",
            {"reason": reason},
        )

        # Block signing and token issuance, keep read + verify. Enterprise.
    def quarantine(self) -> dict[str, Any]:
        return _transport._post(f"/agents/{_transport._segment(self.agent_id)}/quarantine", {})

        # Restore normal signing and token issuance after quarantine.
    def unquarantine(self) -> dict[str, Any]:
        return _transport._post(f"/agents/{_transport._segment(self.agent_id)}/unquarantine", {})

        # Check if this agent is revoked.
    @property
    def is_revoked(self) -> bool:
        data = _transport._get(f"/agents/{_transport._segment(self.agent_id)}/status")
        return require_bool(data, "revoked")

        # Check if this agent is suspended.
    @property
    def is_suspended(self) -> bool:
        data = _transport._get(f"/agents/{_transport._segment(self.agent_id)}/status")
        return require_bool(data, "suspended")

    def preflight(self, action_type: str) -> PreflightResult:
        """Pre-flight check combining revocation, suspension, and policy status.

        Returns a single result indicating whether the agent is cleared to
        perform the given action type. Combines:
        - Agent status (not revoked, not suspended)
        - Policy check (action allowed by org policies)

        Use before executing sensitive actions to catch issues early.

        Fail-closed on error: if a status or policy fetch errors out, the
        check could not complete, so cleared is False and checks_complete is
        False. A transient outage never silently clears a revoked or blocked
        agent. Inspect checks_complete to tell a real verdict from an
        unfinished one.

        Args:
            action_type: The action to check (e.g., "data:read", "api:call").
                Accepts semantic pattern names like "sql-read" which
                auto-expand to their glob equivalents.

        Returns:
            PreflightResult with combined check outcome.
        """
        action_type = resolve_pattern(action_type)
        agent_active = True
        policy_allowed = True
        checks_complete = True
        reasons: list[str] = []

        # Check agent status (revoked / suspended).
        try:
            status_data = _transport._get(f"/agents/{_transport._segment(self.agent_id)}/status")
            if require_bool(status_data, "revoked"):
                agent_active = False
                reasons.append("agent is revoked")
            if require_bool(status_data, "suspended"):
                agent_active = False
                reasons.append("agent is suspended")
        except Exception as exc:
            checks_complete = False
            reasons.append(f"status check failed ({exc}) - could not verify")

        # Check organization policies.
        try:
            policies = _transport._get("/policies")
            if not isinstance(policies, list):
                # A non-list response is anomalous, so fail closed instead of
                # silently clearing on an empty iteration.
                checks_complete = False
                reasons.append("policy check failed (unexpected response) - could not verify")
            else:
                for name in _blocking_policies(policies, action_type):
                    policy_allowed = False
                    reasons.append(f"blocked by policy: {name}")
        except Exception as exc:
            checks_complete = False
            reasons.append(f"policy check failed ({exc}) - could not verify")

        # A failed fetch leaves the verdict unknown, so do not clear on it.
        cleared = agent_active and policy_allowed and checks_complete

        # Build human-readable explanation from check results.
        if cleared:
            explanation = "Allowed: agent is active and action is permitted by policy"
        elif not checks_complete:
            explanation = "Blocked: could not verify (" + "; ".join(reasons) + ")"
        elif not agent_active and "agent is revoked" in reasons:
            explanation = "Blocked: agent has been revoked"
        elif not agent_active and "agent is suspended" in reasons:
            suspend_reason = ""
            for r in reasons:
                if r.startswith("agent is suspended"):
                    suspend_reason = r
                    break
            explanation = f"Blocked: agent is suspended ({suspend_reason})"
        elif not policy_allowed:
            explanation = "Blocked: action not permitted by current policy rules"
        else:
            explanation = "Blocked: " + "; ".join(reasons) if reasons else "Blocked"

        return PreflightResult(
            cleared=cleared,
            agent_active=agent_active,
            policy_allowed=policy_allowed,
            reasons=reasons,
            explanation=explanation,
            checks_complete=checks_complete,
        )

    def get_certificate(self) -> CertificateResponse:
        """Get the agent's identity certificate (ML-DSA public key in PEM).
        Returns: CertificateResponse."""
        data = _transport._get(f"/agents/{_transport._segment(self.agent_id)}/certificate")

        return CertificateResponse(
            agent_id=require_field(data, "agent_id"),
            agent_name=require_field(data, "agent_name"),
            algorithm=require_field(data, "algorithm"),
            public_key_pem=require_field(data, "public_key_pem"),
            key_id=require_field(data, "key_id"),
            created_at=_parse_timestamp(require_field(data, "created_at")),
            is_revoked=require_bool(data, "is_revoked"),
        )

    def create_scope_token(
        self,
        actions: list[str],
        ttl: int = 3600,
        metadata: dict[str, Any] | None = None,
    ) -> "ScopeToken":
        """Issue a portable scope token for cross-org verification.

        Wraps issue_sd_token() with resolved action patterns and returns
        a ScopeToken that can be attached to outbound HTTP requests.

        Args:
            actions: Action patterns (semantic names or raw globs).
            ttl: Token time-to-live in seconds.
            metadata: Optional extra claims to embed.

        Returns:
            ScopeToken ready for to_header() or present().

        Example:
            token = agent.create_scope_token(["sql-read", "http-external"])
            requests.get(url, headers=token.to_header())
        """
        from ..scope import create_scope_token as _create

        return _create(self, actions, ttl=ttl, metadata=metadata)


def get_session_signatures(session_id: str) -> list[SignedActionResponse]:
    """Get signed actions for a session.

    Args:
        session_id: The session ID.

    Returns:
        List of SignedActionResponse with signature details.
    """
    data = _transport._get(f"/sessions/{_transport._segment(session_id)}/signatures")

    return [
        SignedActionResponse(
            signature_id=require_field(sig, "signature_id"),
            agent_id=require_field(sig, "agent_id"),
            action_id=require_field(sig, "action_id"),
            action_type=require_field(sig, "action_type"),
            payload=sig.get("payload"),
            algorithm=require_field(sig, "algorithm"),
            signed_at=_parse_timestamp(require_field(sig, "signed_at")),
            signature_preview=require_field(sig, "signature_preview"),
            verification_url=require_field(sig, "verification_url"),
        )
        for sig in require_list(data)
    ]
