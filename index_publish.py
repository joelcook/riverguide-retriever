"""Publish a complete Linux index directory atomically; readers lock while opening its files."""
import contextlib
import ctypes
import fcntl
import os


@contextlib.contextmanager
def index_lock(path, *, write=False):
    with path.with_suffix(".lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
        yield


def publish(new, active):
    with index_lock(active, write=True):
        if not active.exists():
            new.rename(active)
            return
        libc = ctypes.CDLL(None, use_errno=True)
        # renameat2(RENAME_EXCHANGE) leaves either complete version visible even after a crash.
        status = libc.renameat2(-100, os.fsencode(new), -100, os.fsencode(active), 2)
        if status:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
