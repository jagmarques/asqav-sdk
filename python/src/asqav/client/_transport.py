"""API configuration, retries and the HTTP calls every client function makes."""

from __future__ import annotations

import contextlib
import json as _json
import os
import time
import uuid
from collections.abc import Callable
from http.client import HTTPException
from typing import Any
from urllib.parse import quote as _quote

from .._http import open_no_redirect, require_secure_url
from .._useragent import USER_AGENT
from ..credentials import resolve_api_base, resolve_api_key
from ..retry import with_retry
from ._errors import (
    RESPONSE_ERROR_DOCS_URL,
    APIError,
    AsqavResponseError,
    AuthenticationError,
    RateLimitError,
    _connection_error,
    _error_message,
    _one_line,
)

# Retry configuration for API calls
_MAX_RETRIES = 5


_RETRY_DELAYS = [0.5, 1.0, 2.0, 4.0, 8.0]  # Exponential backoff


# Strict ingest (419): API responses carrying receipts/records never parse
# last-wins; a duplicated member name is a terminal failure, raised loud.
def _strict_response_json(response: Any) -> dict[str, Any]:
    return _strict_json_text(response.text)


def _strict_json_text(raw: str | bytes) -> dict[str, Any]:
    from .. import strict_json

    try:
        text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        result: dict[str, Any] = strict_json.loads(text)
    except (_json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise _non_json_error(exc) from exc
    return result

    # A 2xx body that is not JSON (e.g. a proxy page) is an AsqavResponseError.


def _non_json_error(exc: Exception) -> AsqavResponseError:
    return AsqavResponseError(
        f"the API answered with a non-JSON body ({_one_line(str(exc))}); "
        "check the API base and any proxy in between",
        docs_url=RESPONSE_ERROR_DOCS_URL,
    )

    # Run with exponential backoff retry on rate-limit and network errors.


def _with_retry(func: Callable[[], Any]) -> Any:
    last_error: Exception | None = None
    for attempt, delay in enumerate(_RETRY_DELAYS):
        try:
            return func()
        except (RateLimitError, ConnectionError, TimeoutError) as e:
            last_error = e
            if attempt < len(_RETRY_DELAYS) - 1:
                time.sleep(delay)
    raise last_error


try:
    import httpx

    _HTTPX_AVAILABLE = True
except ImportError:
    _HTTPX_AVAILABLE = False


# API configuration
_api_key: str | None = None


# Same order as init(); see credentials.resolve_api_base.
_api_base: str = resolve_api_base()


# Last base passed to init(); a later init() without one keeps it.
_explicit_api_base: str | None = None


def _join_url(base: str, path: str) -> str:
    """Join ``base`` and ``path`` keeping the base path (``/api/v1``).
    ``urljoin`` drops it for leading-slash paths; urllib needs it."""
    return base.rstrip("/") + "/" + path.lstrip("/")


def _segment(value: object) -> str:
    """Percent-encode one path identifier so a slash cannot add a route."""
    text = str(value)
    # Dot segments survive quote() and urllib collapses them into other routes
    if text in {"", ".", ".."}:
        raise ValueError(f"refusing path identifier {text!r}: not a valid id")
    return _quote(text, safe="")


_client: Any = None


_NO_BODY: Any = object()


# Hybrid GDPR mode: resolved at init() time, overridable per-call. See _mode.py.
_mode: str = "full-payload"


_org_salt: bytes | None = None


#: Per-request HTTP timeout in seconds; init(timeout=...) overrides it.
_timeout: float = 30.0


def health_check() -> dict[str, Any]:
    """Check API connectivity and return the server status dict.
    Raises AuthenticationError (bad key) or APIError (unreachable)."""
    return _get("/health")


def init(
    api_key: str | None = None,
    base_url: str | None = None,
    *,
    mode: str = "auto",
    org_salt: bytes | None = None,
    timeout: float | None = None,
) -> None:
    """Initialize the Asqav SDK.

    Args:
        api_key: Your Asqav API key. Can also be set via ASQAV_API_KEY env var.
        base_url: API base URL. When omitted, a base given to a previous
            init() call in this process stays; otherwise it resolves in this
            order: ``ASQAV_API_URL``, ``ASQAV_API_BASE``, the base saved by
            ``asqav login --api-base``, then ``https://api.asqav.com/api/v1``.
        mode: Wire format for ``Agent.sign``. One of ``"auto"`` (default),
            ``"hash-only"``, or ``"full-payload"``. ``auto`` resolves to
            ``hash-only`` for the Asqav cloud (``*.asqav.com``) and
            ``full-payload`` for self-hosted deployments. The
            ``ASQAV_MODE`` env var is consulted when ``mode="auto"``.
        org_salt: Optional 32-byte salt that you generate and hold. When
            set, hash-only requests use HMAC-SHA-256 keyed by it instead
            of plain SHA-256. Asqav never receives it and cannot recover
            it for you. Leave it unset and the digest is an unsalted
            SHA-256, which can be guessed for a predictable context.
            Salted digests still travel labelled ``sha256``, so a third
            party recomputing per ``docs/fingerprint-spec.md`` would see a
            mismatch; the current backend rejects the body before signing
            (see CAVEAT below), so no signature verifies for this flow.
            CAVEAT: the current backend rejects caller-computed-HMAC
            hash-only bodies (``keyed_digest_requires_context``). Keyed
            digests are server-keyed: send ``context`` (``verified_keyed``).
        timeout: Per-request HTTP timeout in seconds (default 30). The
            harness hook passes its own deadline here so a hung signer
            cannot outlive the gate.

    Raises:
        AuthenticationError: If no API key is provided.

    Example:
        import asqav

        # Using parameter
        asqav.init(api_key="sk_...")

        # Using environment variable
        os.environ["ASQAV_API_KEY"] = "sk_..."
        asqav.init()

        # Force hash-only against a custom URL
        asqav.init(api_key="sk_...", mode="hash-only", org_salt=bytes.fromhex("..."))
    """
    global _api_key, _api_base, _explicit_api_base, _client, _mode, _org_salt, _timeout

    key = resolve_api_key(api_key)
    if not key:
        raise AuthenticationError(
            "API key required. Run `asqav login`, set ASQAV_API_KEY, or pass api_key "
            "to init(). A saved key is read from ~/.asqav/credentials. Get yours at asqav.com"
        )

    explicit_base = base_url or _explicit_api_base
    base = resolve_api_base(explicit_base)
    require_secure_url(base)

    from .._mode import _resolve_mode

    resolved_mode = _resolve_mode(
        api_base_url=base,
        env=os.environ.get("ASQAV_MODE"),
        explicit=mode,
    )
    seconds = float(timeout) if timeout else 30.0
    new_client = None
    if _HTTPX_AVAILABLE:
        new_client = httpx.Client(
            base_url=base,
            headers={"X-API-Key": key, "User-Agent": USER_AGENT},
            timeout=seconds,
            follow_redirects=False,
        )

    # Every check passed: a refused init leaves the old settings in use
    _api_key, _api_base, _explicit_api_base = key, base, explicit_base
    _mode, _org_salt, _timeout = resolved_mode, org_salt, seconds
    # A re-init replaces the client; close the old one so its pool is freed.
    old_client, _client = _client, new_client
    if old_client is not None:
        with contextlib.suppress(Exception):
            old_client.close()


def _idempotency_headers(method: str) -> dict[str, str] | None:
    """One Idempotency-Key per logical POST, reused by every retry of it."""
    return {"Idempotency-Key": uuid.uuid4().hex} if method.upper() == "POST" else None


def _request(method: str, path: str, data: Any = _NO_BODY) -> dict[str, Any]:
    return _send(method, path, data, _idempotency_headers(method))


@with_retry()
def _send(
    method: str, path: str, data: Any, headers: dict[str, str] | None
) -> dict[str, Any]:
    _ensure_initialized()
    require_secure_url(_api_base)
    if _HTTPX_AVAILABLE and _client:
        return _httpx_call(method.lower(), path, data, headers)
    body = None if data is _NO_BODY else data
    return _urllib_request(method, path, body, extra_headers=headers)


def _get(path: str) -> dict[str, Any]:
    return _request("GET", path)


def _post(path: str, data: dict[str, Any]) -> dict[str, Any]:
    return _request("POST", path, data)


def _patch(path: str, data: dict[str, Any]) -> dict[str, Any]:
    return _request("PATCH", path, data)


def _put(path: str, data: dict[str, Any]) -> dict[str, Any]:
    return _request("PUT", path, data)


def _delete(path: str) -> dict[str, Any]:
    return _request("DELETE", path)


    # Send one request on the shared httpx client; transport errors raise.


def _httpx_call(
    verb: str, path: str, data: Any = _NO_BODY, headers: dict[str, str] | None = None
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {} if data is _NO_BODY else {"json": data}
    if headers:
        kwargs["headers"] = headers
    try:
        response = getattr(_client, verb)(path, **kwargs)
    except httpx.RequestError as exc:
        raise _connection_error(_join_url(_api_base, path), exc) from exc
    _handle_response(response)
    result: dict[str, Any] = _strict_response_json(response)
    return result

    # Ensure the SDK is initialized.


def _ensure_initialized() -> None:
    if not _api_key:
        raise AuthenticationError("Call asqav.init() first. Get your API key at asqav.com")


def _refuse_redirect(response: Any) -> None:
    if 300 <= response.status_code < 400:
        raise APIError("redirect refused: the API must answer directly", response.status_code)

    # Handle API response errors.


def _handle_response(response: Any) -> None:
    if response.status_code == 401:
        raise AuthenticationError("Invalid API key")
    elif response.status_code == 429:
        raise RateLimitError("Rate limit exceeded. Upgrade at asqav.com/pricing")
    _refuse_redirect(response)
    if response.status_code >= 400:
        try:
            body = response.json()
        except (ValueError, RecursionError):
            body = None
        text = response.text if isinstance(response.text, str) else ""
        raise APIError(_error_message(response.status_code, text, body), response.status_code)

    # HTTP client using stdlib urllib (used when httpx not installed).


def _urllib_request(
    method: str,
    path: str,
    data: dict[str, Any] | None = None,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    import json
    import urllib.error
    import urllib.request

    url = _join_url(_api_base, path)
    require_secure_url(url)
    headers = {
        "X-API-Key": _api_key,
        "Content-Type": "application/json",
        "User-Agent": USER_AGENT,
        **(extra_headers or {}),
    }

    body = json.dumps(data).encode("utf-8") if data else None

    def _do_request() -> dict[str, Any]:
        request = urllib.request.Request(url, data=body, headers=headers, method=method)
        raw = open_no_redirect(request, timeout=_timeout)
        return _strict_json_text(raw)

    try:
        return _with_retry(_do_request)
    except urllib.error.HTTPError as e:
        if e.code == 401:
            raise AuthenticationError("Invalid API key") from e
        elif e.code == 429:
            raise RateLimitError("Rate limit exceeded") from e
        raise APIError(_error_message(e.code, _http_error_text(e)), e.code) from e
    except (urllib.error.URLError, OSError) as e:
        raise _connection_error(url, e) from e

    # Body of a urllib HTTPError as text, or a note naming why it is unreadable.


def _http_error_text(err: Any) -> str:
    try:
        raw = err.read()
    except (OSError, HTTPException) as exc:
        return f"<unreadable body: {type(exc).__name__}>"
    return raw.decode("utf-8", "replace") if isinstance(raw, bytes) else ""
