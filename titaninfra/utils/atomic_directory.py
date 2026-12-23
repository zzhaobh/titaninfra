"""Install a staged directory without replacing another writer's destination."""

import ctypes
import errno
import os
import sys
from pathlib import Path


def install(stage: Path, dst: Path) -> None:
    """Publish on the same filesystem and reject any existing destination, even an empty directory."""
    libc = ctypes.CDLL(None, use_errno=True)
    a, b = os.fsencode(stage), os.fsencode(dst)
    if sys.platform == "linux":
        status = libc.renameat2(-100, a, -100, b, 1)  # AT_FDCWD, RENAME_NOREPLACE
    elif sys.platform == "darwin":
        status = libc.renamex_np(a, b, 4)  # RENAME_EXCL
    else:
        raise NotImplementedError("exclusive directory rename requires Linux or macOS")
    if status:
        code = ctypes.get_errno()
        if sys.platform == "linux" and code in (errno.EINVAL, errno.EOPNOTSUPP, errno.ENOSYS):
            _install_reserved(Path(stage), Path(dst))
            return
        raise OSError(code, os.strerror(code), dst)


def _install_reserved(stage: Path, dst: Path) -> None:
    """Reserve the name exclusively on mounts without RENAME_NOREPLACE.

    A hard interruption may leave an empty reservation. Readers must still
    require the committed manifest. A nonempty destination blocks rename.
    """
    dst.mkdir(mode=0o700)
    reservation = dst.lstat()
    try:
        stage.rename(dst)
    except BaseException:
        try:
            if os.path.samestat(dst.lstat(), reservation):
                dst.rmdir()
        except OSError:
            # Preserve any files added by another writer and the original error.
            pass
        raise
