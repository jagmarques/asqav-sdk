"""letta (MemGPT) integration for asqav (pip install asqav[letta]).
``AsqavLettaHook(...).wrap_client(Letta(...))`` signs memory access."""

from __future__ import annotations

import logging
from typing import Any

try:
    import letta_client  # noqa: F401
except ImportError as err:
    raise ImportError(
        "letta integration requires letta-client. "
        "Install with: pip install asqav[letta]"
    ) from err

from .._detectors import DetectorBlockedError
from ..client import AsqavRefusedError, UnsignableTextError
from ._base import AsqavAdapter

logger = logging.getLogger("asqav")

_MAX_LEN = 200
_UNSET = object()


class AsqavLettaHook(AsqavAdapter):
    """Hook that signs letta memory read/write governance events.

    Wraps a letta ``Letta`` client instance to intercept memory block
    operations. Signs ``memory:read``, ``memory:read.end``,
    ``memory:read.error``, ``memory:write``, ``memory:write.end``, and
    ``memory:write.error`` events on every memory block access.
    Refusals and detector blocks raise, as does a call
    whose text cannot be signed, before the memory is read or written.

    Args:
        api_key: Optional API key override (uses ``asqav.init()`` default).
        agent_name: Name for an Asqav agent (calls ``Agent.create``).
        agent_id: ID of an existing Asqav agent (calls ``Agent.get``).
    """

    def wrap_client(self, client: Any) -> Any:
        """Wrap a letta Letta client to sign memory block operations.

        Patches ``client.agents.blocks.retrieve`` and
        ``client.agents.blocks.update`` in-place so every memory read and
        write records signed governance events. The original client object
        is returned so it can be used normally.

        Matches letta-client 1.10+ signatures:
        ``retrieve(block_label, *, agent_id)`` and
        ``update(block_label, *, agent_id, value=..., **kwargs)``.
        Partial updates that omit ``value`` are forwarded unchanged and
        do not emit a ``memory:write`` event.

        Args:
            client: A ``letta_client.Letta`` instance.

        Returns:
            The same client instance with signing wired into the blocks API.
        """
        hook = self
        blocks = client.agents.blocks
        original_retrieve = blocks.retrieve
        original_update = blocks.update

        def _signed_retrieve(block_label: str, *, agent_id: str, **kwargs: Any) -> Any:
            try:
                hook._sign_action(
                    "memory:read",
                    {
                        "agent_id": str(agent_id)[:_MAX_LEN],
                        "block_label": block_label,
                    },
                )
            except (AsqavRefusedError, DetectorBlockedError, UnsignableTextError):
                raise
            except Exception as exc:
                logger.warning("asqav memory:read signing failed (fail-open): %s", exc)

            try:
                result = original_retrieve(block_label, agent_id=agent_id, **kwargs)
            except Exception as exc:
                try:
                    hook._sign_action(
                        "memory:read.error",
                        {
                            "agent_id": str(agent_id)[:_MAX_LEN],
                            "block_label": block_label,
                            "error_type": type(exc).__name__,
                            "error": str(exc)[:_MAX_LEN],
                        },
                        result=str(exc),
                    )
                except (AsqavRefusedError, DetectorBlockedError):
                    raise
                except Exception as sign_exc:
                    logger.warning(
                        "asqav memory:read.error signing failed (fail-open): %s", sign_exc
                    )
                raise

            try:
                hook._sign_action(
                    "memory:read.end",
                    {
                        "agent_id": str(agent_id)[:_MAX_LEN],
                        "block_label": block_label,
                        "value_length": len(str(getattr(result, "value", result))),
                    },
                    result=getattr(result, "value", result),
                )
            except (AsqavRefusedError, DetectorBlockedError):
                raise
            except Exception as exc:
                logger.warning(
                    "asqav memory:read.end signing failed (fail-open): %s", exc
                )

            return result

        def _signed_update(
            block_label: str,
            *,
            agent_id: str,
            value: Any = _UNSET,
            **kwargs: Any,
        ) -> Any:
            if value is not _UNSET:
                try:
                    hook._sign_action(
                        "memory:write",
                        {
                            "agent_id": str(agent_id)[:_MAX_LEN],
                            "block_label": block_label,
                            "value_length": len(str(value)),
                            "value_preview": str(value)[:_MAX_LEN],
                        },
                    )
                except (AsqavRefusedError, DetectorBlockedError, UnsignableTextError):
                    raise
                except Exception as exc:
                    logger.warning(
                        "asqav memory:write signing failed (fail-open): %s", exc
                    )

            call_kwargs = {} if value is _UNSET else {"value": value}
            call_kwargs.update(kwargs)

            try:
                result = original_update(block_label, agent_id=agent_id, **call_kwargs)
            except Exception as exc:
                if value is not _UNSET:
                    try:
                        hook._sign_action(
                            "memory:write.error",
                            {
                                "agent_id": str(agent_id)[:_MAX_LEN],
                                "block_label": block_label,
                                "error_type": type(exc).__name__,
                                "error": str(exc)[:_MAX_LEN],
                            },
                            result=str(exc),
                        )
                    except (AsqavRefusedError, DetectorBlockedError):
                        raise
                    except Exception as sign_exc:
                        logger.warning(
                            "asqav memory:write.error signing failed (fail-open): %s",
                            sign_exc,
                        )
                raise

            if value is not _UNSET:
                try:
                    hook._sign_action(
                        "memory:write.end",
                        {
                            "agent_id": str(agent_id)[:_MAX_LEN],
                            "block_label": block_label,
                        },
                        result=value if value is not _UNSET else None,
                    )
                except (AsqavRefusedError, DetectorBlockedError):
                    raise
                except Exception as exc:
                    logger.warning(
                        "asqav memory:write.end signing failed (fail-open): %s", exc
                    )

            return result

        blocks.retrieve = _signed_retrieve
        blocks.update = _signed_update
        return client
