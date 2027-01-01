"""Private file creation for key material and queued contexts."""

from __future__ import annotations

import contextlib
import os
import stat

#: Windows has no fchmod and reports no owner-only mode bits
POSIX_MODES = os.name == "posix"


def write_private_file(path: str | os.PathLike[str], data: bytes) -> None:
    """Create path, which must not exist yet, and remove it if writing fails.

    On POSIX the file has mode 0600, checked before the data is written. On
    Windows the mode is not checked, the folder's access list applies.
    """
    target = os.fspath(path)
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    fd = os.open(target, flags, 0o600)
    try:
        try:
            with os.fdopen(fd, "wb", closefd=False) as handle:
                if POSIX_MODES:
                    os.fchmod(fd, 0o600)
                    if stat.S_IMODE(os.fstat(fd).st_mode) != 0o600:
                        raise PermissionError(f"refusing {target}: file mode is not 0600")
                handle.write(data)
        finally:
            os.close(fd)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(target)
        raise
