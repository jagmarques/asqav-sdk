"""Base adapter class for Asqav framework integrations.

Isolates signing logic from framework callback/hook APIs so breaking changes
affect only the thin framework-facing layer.
"""

from __future__ import annotations

import asyncio
import logging
import re
import uuid

from .. import client as _client
from .._detectors import DetectorBlockedError
from .._sdk_constants import REFUSAL_STATUS_CODES
from ..client import (
    Agent,
    APIError,
    AsqavError,
    AsqavRefusedError,
    SignatureResponse,
    UnsignableTextError,
)


def _raise_if_refused(exc: Exception) -> None:
    if isinstance(exc, AsqavRefusedError):
        raise exc
    if not isinstance(exc, APIError) or exc.status_code is None:
        return
    if exc.status_code in REFUSAL_STATUS_CODES:
        raise AsqavRefusedError(str(exc), exc.status_code) from exc


logger = logging.getLogger("asqav")

__all__ = ["AsqavAdapter"]


    # Convert a CamelCase class name to kebab-case (AsqavX -> asqav-x).
def _class_name_to_agent_name(cls_name: str) -> str:
    # Insert hyphen before uppercase letters, then lowercase
    s = re.sub(r"(?<=[a-z0-9])([A-Z])", r"-\1", cls_name)
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1-\2", s)
    return s.lower()


class AsqavAdapter:
    """Base class for Asqav framework integrations.

    Subclasses call ``_sign_action`` to record governance events. Agent name
    defaults to a kebab-cased subclass class name when neither ``agent_name``
    nor ``agent_id`` is provided.
    """

    def __init__(
        self,
        *,
        api_key: str | None = None,
        agent_name: str | None = None,
        agent_id: str | None = None,
        observe: bool = False,
    ) -> None:
        self._observe = observe

        if _client._transport._api_key is None and api_key is None:
            raise AsqavError("Call asqav.init() first")

        # Explicit key re-inits the client so Agent calls authenticate with it.
        if api_key is not None and api_key != _client._transport._api_key:
            _client.init(api_key)

        if agent_id is not None:
            self._agent: Agent = Agent.get(agent_id)
        else:
            name = agent_name or _class_name_to_agent_name(type(self).__name__)
            self._agent = Agent.create(name)

        self._signatures: list[SignatureResponse] = []
        self._session_id: str | None = None

    def _sign_action(
        self,
        action_type: str,
        context: dict | None = None,
        **compliance_kwargs,
    ) -> SignatureResponse | None:
        """Propagate refusals and detector blocks. Reject unsignable input before a call.
        A transport outage leaves the action unsigned."""
        if self._observe:
            logger.info(
                "OBSERVE: would sign %s with context %s", action_type, context
            )
            return None
        try:
            sig = self._agent.sign(action_type, context, **compliance_kwargs)
            self._signatures.append(sig)
            return sig
        except Exception as exc:
            _raise_if_refused(exc)
            fail_open = isinstance(exc, AsqavError) and not isinstance(exc, UnsignableTextError)
            if isinstance(exc, DetectorBlockedError) or (
                "result" not in compliance_kwargs and not fail_open
            ):
                raise
            _client._agents.warn_unsigned(action_type, exc)
            return None

    async def _sign_action_async(
        self,
        action_type: str,
        context: dict | None = None,
        **compliance_kwargs,
    ) -> SignatureResponse | None:
        """Async-context wrapper for ``_sign_action``, run on a worker thread.
        Agent.sign blocks on HTTP; async hooks must use this."""
        if self._observe:
            logger.info(
                "OBSERVE: would sign %s with context %s", action_type, context
            )
            return None
        return await asyncio.to_thread(
            self._sign_action, action_type, context, **compliance_kwargs
        )

        # Config-only repr: agent identity and mode, never the API key.
    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}("
            f"agent_id={self._agent.agent_id!r}, "
            f"agent_name={self._agent.name!r}, "
            f"observe={self._observe!r})"
        )

        # Start a session to group related signatures.
    def _start_session(self) -> None:
        self._session_id = uuid.uuid4().hex
        self._agent.start_session()

        # End the current session.
    def _end_session(self, status: str = "completed") -> None:
        if self._agent._session_id is not None:
            try:
                self._agent.end_session(status)
            except Exception as exc:
                logger.warning("asqav end_session failed: %s", exc)
        self._session_id = None
