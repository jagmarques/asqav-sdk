"""Haystack integration for asqav (pip install asqav[haystack]).
Add ``AsqavComponent(agent_name=...)`` to a Pipeline to sign its runs."""

from __future__ import annotations

from typing import Optional

try:
    from haystack import component
except ImportError as err:
    raise ImportError(
        "Haystack integration requires haystack-ai. "
        "Install with: pip install asqav[haystack]"
    ) from err

from ._base import AsqavAdapter


@component
class AsqavComponent(AsqavAdapter):
    """Haystack pipeline component that signs data through Asqav governance.

    Signs each pipeline run with data length and metadata keys.
    Signing failures are fail-open; a detector that blocks stops the data.

    Args:
        api_key: Optional API key override (uses asqav.init() default).
        agent_name: Name for a new agent (calls Agent.create).
        agent_id: ID of an existing agent (calls Agent.get).
    """

    @component.output_types(
        data=str,
        metadata=dict,
        signature_id=Optional[str],
    )
    def run(
        self,
        data: str,
        metadata: dict | None = None,
    ) -> dict:
        """Sign data flowing through the pipeline.

        Args:
            data: The data string to process.
            metadata: Optional metadata dict to pass through.

        Returns:
            Dict with data, metadata, and signature_id (None on sign failure).
        """
        resolved_metadata = metadata or {}
        sig = self._sign_action(
            "pipeline:process",
            {
                "data_length": len(data),
                "metadata_keys": list(resolved_metadata.keys()),
            },
            result=data,  # 787: the passthrough data is the outcome.
        )
        return {
            "data": data,
            "metadata": resolved_metadata,
            "signature_id": sig.signature_id if sig else None,
        }
