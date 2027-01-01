"""URL and redirect safety guards shared by the SDK HTTP transports."""

from __future__ import annotations

import urllib.error
import urllib.request
from urllib.parse import urlsplit

_LOOPBACK_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
_DEFAULT_PORTS = {"http": 80, "https": 443}


def is_loopback_host(hostname: str | None) -> bool:
    if not hostname:
        return False
    return hostname.strip("[]").lower() in _LOOPBACK_HOSTS


def require_secure_url(url: str) -> None:
    """Refuse plaintext HTTP unless the host is loopback."""
    parts = urlsplit(url)
    if parts.scheme == "https":
        return
    if parts.scheme == "http" and is_loopback_host(parts.hostname):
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
    if not parts.scheme or not parts.hostname:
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
    """Read one response, refusing redirects and any cross-origin final URL."""
    url = request.full_url
    with _NO_REDIRECT_OPENER.open(request, timeout=timeout) as response:
        status = getattr(response, "status", None)
        if isinstance(status, int) and 300 <= status < 400:
            raise RedirectRefused(f"{url}: refusing redirect response ({status})")
        final_url = response.geturl() if hasattr(response, "geturl") else url
        if isinstance(final_url, str) and final_url and not same_origin(url, final_url):
            raise RedirectRefused(f"{url}: refusing redirect response from {final_url}")
        return response.read()
