"""Private file creation for key material and queued contexts."""

from __future__ import annotations

import contextlib
import os
import stat


def write_private_file(path: str | os.PathLike[str], data: bytes) -> None:
    """Create path exclusively with mode 0600 and verify the mode."""
    target = os.fspath(path)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    fd = os.open(target, flags, 0o600)
    try:
        # Windows has no fchmod and reports no 0600 mode; O_EXCL still holds
        if os.name == "posix":
            os.fchmod(fd, 0o600)
            if stat.S_IMODE(os.fstat(fd).st_mode) != 0o600:
                raise PermissionError(f"refusing {target}: file mode is not 0600")
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            handle.write(data)
    except BaseException:
        if fd != -1:
            os.close(fd)
        with contextlib.suppress(OSError):
            os.unlink(target)
        raise
