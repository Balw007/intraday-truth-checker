"""Does everything the program relies on work on this very PC? And what to send if it does not."""

from __future__ import annotations

import os
import platform
import shutil
import sqlite3
import sys
import tempfile
import time
import zipfile
from collections.abc import Callable
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from truthchecker import __version__
from truthchecker.app.place import Place, load_choices
from truthchecker.app.workspace import Workspace
from truthchecker.core.errors import TruthError
from truthchecker.data.upstream import Upstox
from truthchecker.live.runner import Clock
from truthchecker.records.chain import Chain
from truthchecker.records.files import FileBusy, WriterLock, write_folder, write_whole


def _python(folder: Path, root: Path) -> str:
    return f"Python {platform.python_version()} on {platform.system()} {platform.release()}"


def _packages(folder: Path, root: Path) -> str:
    import numpy
    import pyarrow
    import requests
    import scipy
    import sklearn
    import yaml

    return ", ".join(f"{m.__name__} {m.__version__}" for m in (numpy, scipy, pyarrow, requests, sklearn, yaml))


def _space(folder: Path, root: Path) -> str:
    free = shutil.disk_usage(root).free / 1024**3
    if free < 5:
        raise TruthError(f"only {free:.1f} GB are free on this disk; 5 GB are needed")
    return f"{free:.0f} GB free"


def _files(folder: Path, root: Path) -> str:
    """Write, replace, and replace while another program reads."""
    p = folder / "a.txt"
    write_whole(p, b"one")
    write_whole(p, b"two")
    write_folder(folder / "whole", lambda tmp: write_whole(tmp / "x.txt", b"x"))
    if p.read_bytes() != b"two" or not (folder / "whole" / "x.txt").exists():
        raise TruthError("a file does not hold what was written into it")
    return "files are written whole"


def _two_writers(folder: Path, root: Path) -> str:
    with WriterLock(folder / "lock", "The test"):
        try:
            WriterLock(folder / "lock", "The test").acquire()
        except FileBusy:
            return "a second start is noticed"
    raise TruthError("two programs could write at the same time")


def _record(folder: Path, root: Path) -> str:
    """A chain of rows, a change by hand, and whether it is noticed."""
    c = Chain(folder / "c.db", "check", folder / "copy.json")
    c.append("row", {"a": 1})
    c.close()
    db = sqlite3.connect(folder / "c.db")
    db.execute("DROP TRIGGER rows_no_update")
    db.execute("UPDATE rows SET body='{\"a\":2}' WHERE n=2")
    db.commit()
    db.close()
    try:
        Chain(folder / "c.db", "check", folder / "copy.json").close()
    except TruthError:
        return "a changed row is noticed"
    raise TruthError("a changed row was not noticed")


def _own_records(folder: Path, root: Path) -> str:
    ws, n = Workspace(Place(root)), 0
    for book in (ws.read_registry(), ws.read_days()):
        if book is not None:
            book.chain.verify()
            n += book.chain.head()[0]
            book.chain.close()
    return f"{n} rows fit together"


def _port(folder: Path, root: Path) -> str:
    port = load_choices(root / "config").port
    for k in range(11):
        try:
            HTTPServer(("127.0.0.1", port + k), BaseHTTPRequestHandler, bind_and_activate=True).server_close()
            return f"the pages can use port {port + k}"
        except OSError:
            continue
    raise TruthError(f"no port between {port} and {port + 10} is free")


def _prices(folder: Path, root: Path) -> str:
    source = Upstox()
    source.measure_clock()
    off = source.clock_offset
    now = Clock(lambda: off).now()
    raw = source.today("RELIANCE")
    text = "the price service answers" if len(raw) else "the price service answers, without prices for today"
    return (
        f"{text}; the clock of this PC is {abs(off):.0f} s off, which is allowed for; it is {now:%H:%M} in India"
        if abs(off) >= 2
        else f"{text}; it is {now:%H:%M} in India"
    )


def _speed(folder: Path, root: Path) -> str:
    from truthchecker.data.markets import invent
    from truthchecker.research.selfcheck import Lab

    lab = Lab(root / "config", folder)
    t = invent(lab.years[:140], 20, seed=1)
    from truthchecker.rules.series import TableSeries
    from truthchecker.rules.spec import shipped

    began = time.perf_counter()
    s = TableSeries(t)
    for r in shipped().values():
        r.signals(s)
    took = time.perf_counter() - began
    if took > 25:
        raise TruthError(f"one step of the live part would take about {took:.0f} s; 25 s is the limit")
    return f"fast enough: {took:.1f} s for all strategies"


CHECKS: tuple[tuple[str, Callable[[Path, Path], str], bool], ...] = (
    ("Python", _python, True),
    ("Packages", _packages, True),
    ("Room on the disk", _space, True),
    ("Writing files", _files, True),
    ("Two starts at once", _two_writers, True),
    ("The record notices changes", _record, True),
    ("Your records", _own_records, True),
    ("Address for the pages", _port, True),
    ("Speed", _speed, True),
    ("Price service", _prices, False),
)


def check(root: Path) -> int:
    """Prints one line for each check. The last one needs the internet and does not stop the others from being fine."""
    print(f"\n  Intraday Truth Checker {__version__}: does this PC have what it needs?\n")
    bad = 0
    for title, work, must in CHECKS:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            try:
                sign, text = "ok ", work(Path(tmp), root)
            except TruthError as exc:
                sign, text = ("BAD" if must else " ? "), str(exc)
            except Exception as exc:  # the check itself broke: that is an answer too
                sign, text = "BAD", f"{type(exc).__name__}: {exc}"
        bad += sign == "BAD"
        print(f"  [{sign}] {title:28} {text}")
    print(
        "\n  Everything needed is there.\n"
        if not bad
        else f"\n  {bad} problem(s). Double-click SEND_HELP and send the file it makes.\n"
    )
    return 1 if bad else 0


def pack(root: Path) -> Path:
    """Logs, settings, versions and the records, without prices. Nothing is sent anywhere."""
    target = root / f"help_{datetime.now():%Y%m%d_%H%M}.zip"
    about = [
        f"program {__version__}",
        platform.platform(),
        f"python {sys.version}",
        f"folder {root}",
        f"processors {os.cpu_count()}",
    ]
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("about.txt", "\n".join(about))
        for pattern in (
            "logs/*.log*",
            "config/*.yaml",
            "my_strategies/*.yaml",
            "records/*.db",
            "practice/records/*.db",
            "replay/records/*.db",
            "setup_log.txt",
        ):
            for p in sorted(root.glob(pattern)):
                if p.stat().st_size < 50_000_000:
                    z.write(p, p.relative_to(root).as_posix())
        for p in sorted((root / "data").glob("**/*.json")) if (root / "data").exists() else []:
            if p.stat().st_size < 5_000_000:
                z.write(p, p.relative_to(root).as_posix())
    return target


__all__ = ["CHECKS", "check", "pack"]
