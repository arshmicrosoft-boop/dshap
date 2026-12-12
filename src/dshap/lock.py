"""Cross-process exclusion for a job's run directory.

The job registry makes work *content-addressed*, not exclusive: two processes
that submit the same spec resolve to the same ``job_id`` and the same
``runs/<job_id>/`` directory. For the SQLite row that is harmless (the same
result is written twice), but the run directory also holds the TMC checkpoint
log, which is append-only. Two processes appending to one log interleave records
and can leave a torn tail, after which the checkpoint either reports gaps or
replays values that were never computed.

An advisory file lock closes that hole. It is the smallest mechanism that is
correct across processes, and it is released by the kernel if the holder is
killed, which is exactly the reclaim-the-crashed-run behaviour the checkpoint is
for. A database row cannot express that: a ``running`` status left behind by a
SIGKILL is indistinguishable from a live one.

The lock is advisory (both parties must use it) and non-blocking: a second
process gets a clear error instead of silently queueing behind a multi-hour run.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, Any

__all__ = ["LockUnavailableError", "exclusive_lock"]

if os.name == "nt":  # pragma: no cover - exercised on Windows CI only
    import msvcrt

    # typeshed gates the msvcrt API on `sys.platform == "win32"`, so the
    # attribute access is invisible to a Linux typecheck. Same escape hatch the
    # job store uses for `ctypes.windll`.
    _msvcrt: Any = msvcrt
else:
    import fcntl

    _msvcrt = None


class LockUnavailableError(RuntimeError):
    """Raised when another process already holds the lock."""


def _acquire(handle: IO[bytes]) -> None:
    if os.name == "nt":  # pragma: no cover - Windows only
        # Windows locks a byte range, so guarantee the byte exists first.
        handle.seek(0, os.SEEK_END)
        if handle.tell() == 0:
            handle.write(b"\0")
            handle.flush()
        handle.seek(0)
        try:
            _msvcrt.locking(handle.fileno(), _msvcrt.LK_NBLCK, 1)
        except OSError as exc:
            raise LockUnavailableError("lock is held by another process") from exc
        return
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        raise LockUnavailableError("lock is held by another process") from exc


def _release(handle: IO[bytes]) -> None:
    if os.name == "nt":  # pragma: no cover - Windows only
        handle.seek(0)
        _msvcrt.locking(handle.fileno(), _msvcrt.LK_UNLCK, 1)
        return
    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


@contextmanager
def exclusive_lock(path: str | Path, *, message: str | None = None) -> Iterator[None]:
    """Hold an exclusive, non-blocking lock on ``path`` for the block.

    Args:
        path: Lock file to create/use. Its parent directory is created.
        message: Error text used for :class:`LockUnavailableError`; defaults to a
            message naming the lock file.

    Raises:
        LockUnavailableError: If another process (or another open handle in this
            process) already holds the lock.
    """
    lock_path = Path(path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a+b")
    try:
        try:
            _acquire(handle)
        except LockUnavailableError as exc:
            raise LockUnavailableError(
                message or f"another process holds the lock on {lock_path}"
            ) from exc
        try:
            yield
        finally:
            _release(handle)
    finally:
        handle.close()
