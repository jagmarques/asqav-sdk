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


def require_secure_url(url: str, *, allow_loopback: bool = True) -> None:
    """Refuse plaintext HTTP unless the host is loopback."""
    parts = urlsplit(url)
    if parts.scheme == "https":
        return
    if allow_loopback and parts.scheme == "http" and is_loopback_host(parts.hostname):
        return
    raise ValueError(
        f"refusing insecure URL {url!r}: https is required"
        " (http is allowed only for loopback hosts)"
    )


def _origin(url: str) -> tuple[str, str, int | None]:
    parts = urlsplit(url)
    try:
        port = parts.port
    except ValueError:
        return "", "", -1
    if port is None:
        port = _DEFAULT_PORTS.get(parts.scheme.lower())
    return parts.scheme.lower(), (parts.hostname or "").lower(), port


def same_origin(left: str, right: str) -> bool:
    return _origin(left) == _origin(right)


class RedirectRefused(urllib.error.URLError):
    """Refuse a redirect so credentials never replay to another origin."""


class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise RedirectRefused(f"{req.full_url}: refusing redirect to {newurl}")


_opener_installed = False


def ensure_no_redirect_opener() -> None:
    """Install a urllib opener that raises instead of following redirects."""
    global _opener_installed
    if not _opener_installed:
        opener = urllib.request.build_opener(NoRedirectHandler)
        urllib.request.install_opener(opener)
        _opener_installed = True


def open_no_redirect(
    request: urllib.request.Request, *, timeout: float | None = None
) -> bytes:
    """Read one response, refusing redirects and any cross-origin final URL."""
    ensure_no_redirect_opener()
    url = request.full_url
    with urllib.request.urlopen(request, timeout=timeout) as response:
        status = getattr(response, "status", None)
        if isinstance(status, int) and 300 <= status < 400:
            raise RedirectRefused(f"{url}: refusing redirect response ({status})")
        final_url = response.geturl() if hasattr(response, "geturl") else url
        if isinstance(final_url, str) and final_url and not same_origin(url, final_url):
            raise RedirectRefused(f"{url}: refusing redirect response from {final_url}")
        return response.read()
