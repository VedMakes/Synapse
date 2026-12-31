"""The few things Windows, macOS and Linux do differently."""

from __future__ import annotations

from contextlib import suppress
import os
from pathlib import Path
import signal
import subprocess
import time
from typing import Any, BinaryIO

WINDOWS = os.name == "nt"
if WINDOWS:
    import msvcrt
else:
    import fcntl

# Every way a person or another program asks this one to stop; Windows adds Ctrl+Break.
STOP_SIGNALS = tuple(getattr(signal, name) for name in ("SIGINT", "SIGTERM", "SIGBREAK") if hasattr(signal, name))
REPLACE_WAIT_S = 1.0


def replace(source: str | Path, destination: str | Path) -> None:
    """Move a file or a new folder into place in one step.

    Windows refuses while another program has the destination open, which a
    reader or a virus scanner only does for a moment, so wait for it there.
    """

    deadline = time.monotonic() + (REPLACE_WAIT_S if WINDOWS else 0.0)
    while True:
        try:
            os.replace(source, destination)
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.02)


def fsync_dir(path: Path) -> None:
    """Make a folder's new names survive a power cut; Windows has no such call."""

    if WINDOWS:
        return
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def lock(stream: BinaryIO) -> None:
    """Take the only lock on an open file; raise ``BlockingIOError`` when someone else has it."""

    if not WINDOWS:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return
    stream.seek(0)
    try:
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError as exc:
        raise BlockingIOError(str(exc)) from exc


def unlock(stream: BinaryIO) -> None:
    if not WINDOWS:
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        return
    stream.seek(0)
    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


# Popen options that make a program and all it starts one group, so that they can be stopped together.
OWN_GROUP: dict[str, Any] = (
    {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if WINDOWS else {"start_new_session": True}
)


def ask_to_stop(process: subprocess.Popen[Any]) -> None:
    """Send a program started with ``OWN_GROUP``, and all it started, one of the ``STOP_SIGNALS``."""

    with suppress(ProcessLookupError):
        if WINDOWS:
            process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            os.killpg(process.pid, signal.SIGTERM)


def kill(process: subprocess.Popen[Any]) -> None:
    """End a program started with ``OWN_GROUP``, and all it started, at once."""

    if WINDOWS:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True, check=False)
    else:
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
