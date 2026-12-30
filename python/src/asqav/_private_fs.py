"""Private file creation for key material and queued contexts."""

from __future__ import annotations

import os
import stat


def write_private_file(path: str | os.PathLike[str], data: bytes) -> None:
    """Create path exclusively with mode 0600 and verify the mode."""
    target = os.fspath(path)
    fd = os.open(target, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        os.fchmod(fd, 0o600)
        if stat.S_IMODE(os.fstat(fd).st_mode) != 0o600:
            raise PermissionError(f"refusing {target}: file mode is not 0600")
        with os.fdopen(fd, "wb") as handle:
            fd = -1
            handle.write(data)
    finally:
        if fd != -1:
            os.close(fd)
