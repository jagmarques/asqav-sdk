"""Ergonomic signing: ``@asqav.sign`` decorator and ``asqav.session()`` (sync + async)."""

from __future__ import annotations

import functools
import inspect
import logging
from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager, contextmanager
from typing import Any, TypeVar

from .client import (
    Agent,
    SessionResponse,
    SignatureResponse,
    get_agent,
)
from .client._agents import sign_error, signed_body

logger = logging.getLogger("asqav")

F = TypeVar("F")


def _end_session(agent: Agent, status: str) -> None:
    """End a session; a failure never replaces the outcome of its body."""
    try:
        agent.end_session(status=status)
    except Exception as exc:
        logger.warning("asqav end_session failed, the session stays open: %s", exc)


# === Session context manager ===


    # Groups sign calls under a single session; created by :func:`session`.
class Session:

    def __init__(self, agent: Agent, session_response: SessionResponse) -> None:
        self._agent = agent
        self._session_response = session_response

    @property
    def session_id(self) -> str:
        return self._session_response.session_id

        # Sign an action within this session.
    def sign(
        self,
        action_type: str,
        context: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> SignatureResponse:
        return self._agent.sign(action_type, context, **kwargs)


    # Context manager grouping sign calls; signs ``session:error`` on exception.
@contextmanager
def session() -> Generator[Session, None, None]:
    agent = get_agent()
    session_resp = agent.start_session()
    sess = Session(agent, session_resp)

    try:
        yield sess
    except Exception as e:
        # Sign the error before ending the session
        try:
            sign_error(agent, "session:error", e, error_type=type(e).__name__)
        finally:
            _end_session(agent, "error")
        raise
    else:
        _end_session(agent, "completed")


    # Async counterpart of :func:`session`; signs ``session:error`` on error.
@asynccontextmanager
async def async_session() -> AsyncGenerator[Session, None]:
    agent = get_agent()
    session_resp = agent.start_session()
    sess = Session(agent, session_resp)

    try:
        yield sess
    except Exception as e:
        try:
            sign_error(agent, "session:error", e, error_type=type(e).__name__)
        finally:
            _end_session(agent, "error")
        raise
    else:
        _end_session(agent, "completed")


# === sign decorator ===


def sign(func: Any = None, *, action_type: str | None = None, strict: bool = False) -> Any:
    """Sign each call BEFORE the body runs (fail-closed; sync and async).
    After it a failure warns; strict raises ResultNotSignedError on a result."""

    def decorator(fn: Any) -> Any:
        call_type = action_type or "function:call"

        if inspect.iscoroutinefunction(fn):

            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                agent = get_agent()

                agent.sign(
                    action_type=call_type,
                    context={
                        "function": fn.__name__,
                        "module": fn.__module__,
                        "args_count": len(args),
                    },
                )

                with signed_body(agent, fn, strict) as signed:
                    result = await fn(*args, **kwargs)
                return signed(result)

            return async_wrapper

        else:

            @functools.wraps(fn)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                agent = get_agent()

                agent.sign(
                    action_type=call_type,
                    context={
                        "function": fn.__name__,
                        "module": fn.__module__,
                        "args_count": len(args),
                    },
                )

                with signed_body(agent, fn, strict) as signed:
                    result = fn(*args, **kwargs)
                return signed(result)

            return sync_wrapper

    if func is not None:
        # Called without parens: @asqav.sign
        return decorator(func)
    # Called with parens: @asqav.sign(action_type="x")
    return decorator
