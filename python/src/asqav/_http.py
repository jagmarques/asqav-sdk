"""URL and redirect safety guards shared by the SDK HTTP transports."""

from __future__ import annotations

import re
import urllib.error
import urllib.request
from urllib.parse import urlsplit

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_DEFAULT_PORTS = {"http": 80, "https": 443}
_NOT_IN_A_HOST = re.compile(r"[\s%<>^|\\]")


def is_loopback_host(hostname: str | None) -> bool:
    if not hostname:
        return False
    return hostname.strip("[]").lower() in _LOOPBACK_HOSTS


def require_secure_url(url: str) -> None:
    """Refuse a URL without a valid host and port, and HTTP beyond loopback."""
    origin = _origin(url)
    if origin is None:
        raise ValueError(f"refusing URL {url!r}: it names no valid scheme, host and port")
    scheme, host, _port = origin
    if scheme == "https" or (scheme == "http" and is_loopback_host(host)):
        return
    raise ValueError(
        f"refusing insecure URL {url!r}: https is required"
        " (http is allowed only for loopback hosts)"
    )


def _origin(url: str) -> tuple[str, str, int | None] | None:
    """Scheme, host and port of url, or None when it names no valid origin."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return None
    if not parts.scheme or not parts.hostname or _NOT_IN_A_HOST.search(parts.hostname):
        return None
    scheme = parts.scheme.lower()
    return scheme, parts.hostname.lower(), _DEFAULT_PORTS.get(scheme) if port is None else port


def same_origin(left: str, right: str) -> bool:
    """Compare two origins; a URL without a valid one never matches."""
    origin = _origin(left)
    return origin is not None and origin == _origin(right)


class RedirectRefused(urllib.error.URLError):
    """Refuse a redirect so credentials never replay to another origin."""


class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RedirectRefused(f"{req.full_url}: refusing redirect to {newurl}")


# Private opener: never installed process-wide, so host urlopen stays untouched
# and a later install_opener cannot make SDK calls follow redirects
_NO_REDIRECT_OPENER = urllib.request.build_opener(NoRedirectHandler)


def open_no_redirect(
    request: urllib.request.Request, *, timeout: float | None = None
) -> bytes:
    """Read one response, refusing redirects and any other or unknown origin."""
    url = request.full_url
    with _NO_REDIRECT_OPENER.open(request, timeout=timeout) as response:
        status = getattr(response, "status", None)
        if isinstance(status, int) and 300 <= status < 400:
            raise RedirectRefused(f"{url}: refusing redirect response ({status})")
        final_url = getattr(response, "geturl", lambda: None)()
        if not isinstance(final_url, str) or not same_origin(url, final_url):
            raise RedirectRefused(f"{url}: refusing redirect response from {final_url!r}")
        return response.read()
