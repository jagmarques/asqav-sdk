"""Values the Python and TypeScript SDKs share, read from sdk_constants.json."""

from __future__ import annotations

import json
from importlib.resources import files

#: Cloud "no" statuses: 400 agent revoked, 403 halt/scope, 412 precondition.
#: Outage (no answer, timeout, 5xx) is not in this set.
REFUSAL_STATUS_CODES: frozenset[int] = frozenset({400, 403, 412})

SDK_CONSTANTS: dict[str, str] = json.loads(
    files("asqav").joinpath("sdk_constants.json").read_text(encoding="utf-8")
)
