"""Safe files on an ordinary PC: whole or not at all, one writer, patient when another program has a file open."""

from __future__ import annotations

import contextlib
import itertools
import os
import shutil
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import TracebackType
from typing import IO, TypeVar

from truthchecker.core.errors import TruthError

T = TypeVar("T")
PATIENCE = 30.0  # seconds to wait for a virus scanner or a sync program to let go of a file
LEAST_FREE = 2 * 1024**3  # bytes
_number = itertools.count()


class FileBusy(TruthError):
    """Another program holds a file."""


class DiskFull(TruthError):
    """Too little room to go on safely."""


def patiently[T](
    action: Callable[[], T], what: str, patience: float = PATIENCE, sleep: Callable[[float], None] = time.sleep
) -> T:
    """Repeat while another program has the file open. Windows reports that as PermissionError."""
    waited, pause = 0.0, 0.1
    while True:
        try:
            return action()
        except PermissionError as exc:
            if waited >= patience:
                raise FileBusy(f"{what} is in use by another program or may not be changed ({exc.strerror})") from None
            sleep(pause)
            waited += pause
            pause = min(pause * 2, 2.0)


def read_bytes(path: Path) -> bytes:
    return patiently(path.read_bytes, path.name)


def _beside(path: Path) -> Path:
    """A temporary name that no other thread or program uses."""
    return path.with_name(f".{path.name}.{os.getpid()}.{next(_number)}.tmp")


def write_whole(path: Path, content: bytes) -> None:
    """The old file stays as it is until the new one is safely on the disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _beside(path)
    try:
        with tmp.open("wb") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        patiently(lambda: os.replace(tmp, path), path.name)
    finally:
        with contextlib.suppress(OSError):
            tmp.unlink()
    _sync_folder(path.parent)


def write_folder(final: Path, fill: Callable[[Path], None]) -> None:
    """A whole folder appears at once or not at all. An existing one is never touched."""
    if final.exists():
        raise TruthError(f"{final.name} exists already and is never overwritten")
    final.parent.mkdir(parents=True, exist_ok=True)
    tmp = _beside(final)
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir()
    try:
        fill(tmp)
        for p in tmp.rglob("*"):
            if p.is_file():
                with p.open("rb+") as f:
                    os.fsync(f.fileno())
        patiently(lambda: os.replace(tmp, final), final.name)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    _sync_folder(final.parent)


def _sync_folder(folder: Path) -> None:
    if sys.platform == "win32":  # Windows does this on its own
        return
    fd = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def check_space(folder: Path, least: int = LEAST_FREE) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(folder).free
    if free < least:
        raise DiskFull(f"only {free / 1024**3:.1f} GB free on the disk; {least / 1024**3:.0f} GB are needed")


class WriterLock:
    """Held for as long as a program may write a file. The system releases it even after a crash."""

    def __init__(self, path: Path, what: str):
        self.path, self.what = path, what
        self._file: IO[bytes] | None = None

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        f = self.path.open("a+b")
        try:
            if sys.platform == "win32":
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.close()
            raise FileBusy(f"{self.what} is already running in another window") from None
        self._file = f

    def release(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> WriterLock:
        self.acquire()
        return self

    def __exit__(self, a: type[BaseException] | None, b: BaseException | None, c: TracebackType | None) -> None:
        self.release()
