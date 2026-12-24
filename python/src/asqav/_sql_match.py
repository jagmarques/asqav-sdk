"""Policy rule match for preflight, read as the API reads it.
`data:write:sql:DELETE ..` must match `data:write:sql:*` and `data:delete:*`."""

from __future__ import annotations

import re
from fnmatch import fnmatchcase

_WRITE_SQL_PREFIX = "data:write:sql:"
_DELETE_SQL_PREFIX = "data:delete:sql:"

# Destructive SQL verbs as whole words (non-letter boundary on each side).
# Underscore separates words: DELETE_FROM matches, deleted_at does not.
_DESTRUCTIVE_VERB_RE = re.compile(
    r"(?<![A-Za-z])(DELETE|DROP|TRUNCATE|ALTER|GRANT|REVOKE|REPLACE|COPY|UPSERT)(?![A-Za-z])",
    re.IGNORECASE,
)


def _with_delete_form(action_type: str) -> list[str]:
    """The action_type plus a `data:delete:sql:` form if destructive."""
    if not action_type.startswith(_WRITE_SQL_PREFIX):
        return [action_type]
    suffix = action_type[len(_WRITE_SQL_PREFIX) :]
    if _DESTRUCTIVE_VERB_RE.search(suffix):
        return [action_type, _DELETE_SQL_PREFIX + suffix]
    return [action_type]


def action_candidates(action_type: str) -> list[str]:
    """Return match candidates for policy evaluation, trimmed and lowercased."""
    return _with_delete_form(action_type.strip().lower())


def matches_pattern(pattern: str, action_type: str) -> bool:
    """Return True if any candidate for action_type matches the whole glob.
    Compared as given, like the API, and again trimmed and lowercased."""
    folded = pattern.strip().lower()
    return any(fnmatchcase(c, pattern) for c in _with_delete_form(action_type)) or any(
        fnmatchcase(c, folded) for c in action_candidates(action_type)
    )
