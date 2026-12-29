"""Values the Python and TypeScript SDKs share, read from sdk_constants.json."""

from __future__ import annotations

import json
from importlib.resources import files
from typing import TypedDict

REFUSAL_STATUS_CODES: frozenset[int] = frozenset({400, 403, 412})

class _SDKConstants(TypedDict):
    BLOCK_POLICY_ACTIONS: list[str]
    CODE_AUTHORSHIP_DOCS_URL: str
    KID_NOT_COVERED_NOTE: str
    POLICY_ACTIONS: list[str]
    RESPONSE_ERROR_DOCS_URL: str
    RISK_ACCEPTANCE_DOCS_URL: str
    SHA256_HEX_PATTERN: str
    TOOL_FINGERPRINT_PATTERN: str
    UNCOVERED_TEXT_NOTE: str


SDK_CONSTANTS: _SDKConstants = json.loads(
    files("asqav").joinpath("sdk_constants.json").read_text(encoding="utf-8")
)

POLICY_ACTIONS = SDK_CONSTANTS["POLICY_ACTIONS"]
BLOCK_POLICY_ACTIONS = SDK_CONSTANTS["BLOCK_POLICY_ACTIONS"]
