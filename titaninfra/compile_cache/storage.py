"""Choose storage for native builds before importing any training libraries."""

import os
import tempfile
from pathlib import Path

_SHM = Path("/dev/shm")


def _can_load_builds(path: Path) -> bool:
    # Directory search permission alone does not allow mapping executable .so pages.
    try:
        if not path.is_dir() or not os.access(path, os.W_OK | os.X_OK):
            return False
        mount = os.statvfs(path)
    except OSError:
        return False
    return not (mount.f_flag & getattr(os, "ST_NOEXEC", 0)) and mount.f_bavail > 0


def default_storage() -> Path:
    """Probe only implicit defaults. The caller owns any explicit deployment path."""
    if _can_load_builds(_SHM):
        return _SHM
    for candidate in (Path(tempfile.gettempdir()), Path("/tmp")):
        if _can_load_builds(candidate):
            return candidate.resolve()
    raise OSError("No writable temporary filesystem allows native builds. Set LOCAL_CACHE_ROOT.")


def launcher_root() -> Path:
    """Keep the launcher's existing shared-memory layout on compatible hosts."""
    base = default_storage()
    if base == _SHM:
        return base / "refmoe_pretrain_cache"
    root = base / f"titaninfra-launch-{os.geteuid()}"
    root.mkdir(mode=0o700, exist_ok=True)
    info = root.lstat()
    if root.is_symlink() or info.st_uid != os.geteuid() or info.st_mode & 0o077:
        raise OSError(f"Expected a private launcher directory at {root}. Set LOCAL_CACHE_ROOT.")
    return root


if __name__ == "__main__":
    print(launcher_root())
