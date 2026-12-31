"""Module-level agent access: the global agent, secure() and govern()."""

from __future__ import annotations

import contextlib
import functools
import inspect
import os
import sys
import threading
from collections.abc import Callable, Iterator
from typing import Any, cast, overload

from .._detectors import DetectorBlockedError
from . import _transport
from ._agent import Agent
from ._common import F, _parse_timestamp, logger
from ._errors import ResultNotSignedError, _wrong_shape, require_field, require_list, require_object


def emergency_halt(org_id: str, reason: str = "emergency") -> dict:
    """Raise an org-wide emergency halt. Use in emergencies only.

    Calls POST /orgs/{org_id}/emergency-halt. Requires an admin/owner session
    token (ASQAV_SESSION_TOKEN), not an agent API key.
    """
    return _transport._post(
        f"/orgs/{_transport._segment(org_id)}/emergency-halt", {"reason": reason}
    )


def govern(
    api_key: str | None = None,
    agent_name: str = "default-agent",
    agent_id: str | None = None,
    *,
    algorithm: str = "ml-dsa-65",
    capabilities: list[str] | None = None,
    base_url: str | None = None,
    mode: str = "auto",
    org_salt: bytes | None = None,
) -> "Agent":
    """One-call governance entrypoint: init + Agent.create (or Agent.get).

    Composes init() and Agent.create() so the minimum setup is one call.
    Pass api_key (or set ASQAV_API_KEY) and an agent name; everything else
    is optional. Existing agents can be retrieved by passing agent_id.

    Args:
        api_key: Asqav API key. Defaults to ASQAV_API_KEY env var.
        agent_name: Human-readable name for the new agent.
        agent_id: If supplied, retrieves the existing agent instead of creating.
        algorithm: Signing algorithm. Defaults to "ml-dsa-65" (FIPS 204).
        capabilities: Capability strings for the new agent.
        base_url: Override API base URL (for testing).
        mode: Wire mode - "auto" (default), "hash-only", or "full-payload".
        org_salt: Optional 32-byte HMAC salt for hash-only mode. See
            init() for the ``keyed_digest_requires_context`` caveat.

    Returns:
        A ready-to-use Agent instance.

    Raises:
        AuthenticationError: If no API key is provided.
        APIError: If agent creation or retrieval fails.

    Example:
        import asqav

        agent = asqav.govern(api_key="sk_...", agent_name="my-agent")
        sig = agent.sign("api:call", {"model": "gpt-4"})
    """
    _transport.init(api_key=api_key, base_url=base_url, mode=mode, org_salt=org_salt)
    if agent_id is not None:
        return Agent.get(agent_id)
    return Agent.create(agent_name, algorithm=algorithm, capabilities=capabilities)


# Global agent for decorators
_global_agent: Agent | None = None


_global_agent_lock = threading.Lock()


def get_agent() -> Agent:
    """Get the global agent for decorator use; raises AsqavError if unset."""
    global _global_agent
    if _global_agent is None:
        # Serialise auto-creation: racing first calls would register duplicates.
        with _global_agent_lock:
            if _global_agent is None:
                name = _auto_generate_name()
                _global_agent = Agent.create(name)
    return _global_agent


def _listed_agent_text(row: Any, field: str) -> str:
    value = require_field(row, field)
    if not isinstance(value, str):
        raise _wrong_shape(f"agent field '{field}' must be text")
    return value


def list_agents() -> list[Agent]:
    """Return every agent visible to the current API key.

    Public surface for the same data ``asqav agents list`` shows. Use this
    in dashboards, scripts, and notebooks instead of reaching into
    ``asqav.client._get('/agents')``.
    """
    data = _transport._get("/agents")
    raw = require_list(data if isinstance(data, list) else require_object(data).get("agents", []))
    out: list[Agent] = []
    for a in raw:
        out.append(
            Agent(
                agent_id=_listed_agent_text(a, "agent_id"),
                name=_listed_agent_text(a, "name"),
                public_key=a.get("public_key", ""),
                key_id=a.get("key_id", ""),
                algorithm=a.get("algorithm", ""),
                capabilities=a.get("capabilities", []),
                created_at=_parse_timestamp(a.get("created_at", 0)),
            )
        )
    return out


    # Generate an agent name from environment.
def _auto_generate_name() -> str:
    env_name = os.environ.get("ASQAV_AGENT_NAME")
    if env_name:
        return env_name

    if hasattr(sys, "argv") and sys.argv:
        import pathlib

        script_path = pathlib.Path(sys.argv[0])
        return f"agent-{script_path.stem}"

    return "asqav-agent"


def warn_unsigned(action_type: str, exc: Exception) -> None:
    """Say that an action which already ran has no receipt."""
    logger.warning(
        "asqav signing failed (fail-open), %s is not recorded: %s", action_type, exc
    )


def sign_error(agent: Agent, action_type: str, exc: Exception, **context: Any) -> None:
    """Sign the error of a body; only a blocking detector replaces it."""
    try:
        text = str(exc)
        agent.sign(action_type=action_type, context={**context, "error": text}, result=text)
    except DetectorBlockedError:
        raise
    except Exception as failure:
        warn_unsigned(action_type, failure)


@contextlib.contextmanager
def signed_body(
    agent: Agent, func: Callable[..., Any], strict: bool
) -> Iterator[Callable[[Any], Any]]:
    """Sign an error of the body; yield the signer of its result."""

    def signed(result: Any) -> Any:
        action_type = "function:result"
        try:
            agent.sign(
                action_type=action_type,
                context={"function": func.__name__, "success": True},
                result=result,
            )
        except DetectorBlockedError:
            raise
        except Exception as exc:
            if strict:
                raise ResultNotSignedError(action_type, result) from exc
            warn_unsigned(action_type, exc)
        return result

    try:
        yield signed
    except Exception as e:
        sign_error(agent, "function:error", e, function=func.__name__)
        raise


def _sign_call(func: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]) -> Agent:
    """Sign a call before its body runs."""
    agent = get_agent()
    if agent._session_id is None:
        agent.start_session()
    agent.sign(
        action_type="function:call",
        context={
            "function": func.__name__,
            "module": func.__module__,
            "args_count": len(args),
            "kwargs_keys": list(kwargs.keys()),
        },
    )
    return agent


def _run_signed(fn: F, strict: bool, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    with signed_body(_sign_call(fn, args, kwargs), fn, strict) as signed:
        result = fn(*args, **kwargs)
    return signed(result)


async def _arun_signed(fn: F, strict: bool, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:
    with signed_body(_sign_call(fn, args, kwargs), fn, strict) as signed:
        result = await fn(*args, **kwargs)
    return signed(result)


def _secured(func: F | None, strict: bool, run: Callable[..., Any]) -> F | Callable[[F], F]:
    """Wrap func in run; without func, return the decorator."""

    def decorator(fn: F) -> F:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            return run(fn, strict, args, kwargs)

        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            return await run(fn, strict, args, kwargs)

        chosen = async_wrapper if inspect.iscoroutinefunction(run) else wrapper
        return cast(F, functools.wraps(fn)(chosen))

    return decorator if func is None else decorator(func)


@overload
def secure(func: F, *, strict: bool = False) -> F: ...


@overload
def secure(func: None = None, *, strict: bool = False) -> Callable[[F], F]: ...


def secure(func: F | None = None, *, strict: bool = False) -> F | Callable[[F], F]:
    """Sign each call before the body runs; an unsigned call never runs.
    After it a failure warns; strict raises ResultNotSignedError on a result."""
    return _secured(func, strict, _run_signed)


@overload
def secure_async(func: F, *, strict: bool = False) -> F: ...


@overload
def secure_async(func: None = None, *, strict: bool = False) -> Callable[[F], F]: ...


def secure_async(func: F | None = None, *, strict: bool = False) -> F | Callable[[F], F]:
    """Async version of the ``secure`` decorator."""
    return _secured(func, strict, _arun_signed)
