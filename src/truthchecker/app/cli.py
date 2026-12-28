"""Commands. Without one, the program starts: it follows the exchange and shows its pages in the browser.

start            the usual way (START.bat)
practice         the same on an invented exchange, a minute in a second (PRACTICE_DAY.bat)
replay           the last real session once more with its real prices, a minute in half a second (REPLAY_DAY.bat)
check            looks whether this PC has everything the program needs (CHECK_PC.bat)
pack             puts logs and records into one file for whoever helps (SEND_HELP.bat)
adopt FOLDER     takes over the price files of the first version of this program; its folder is only read
work KIND ...    one piece of heavy work; the pages start these by themselves
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import sys
import time
import urllib.request
import webbrowser
from logging.handlers import RotatingFileHandler
from pathlib import Path

from truthchecker import __version__
from truthchecker.app import pc, work
from truthchecker.app.follow import Follower, practice, replay
from truthchecker.app.jobs import Jobs
from truthchecker.app.place import Place
from truthchecker.app.server import Pages, Server
from truthchecker.app.workspace import Workspace
from truthchecker.core.errors import TruthError
from truthchecker.records.files import FileBusy, WriterLock

log = logging.getLogger("program")


class _Lines(logging.Formatter):
    """One line of JSON for each message, so that a program can read the log too."""

    def format(self, r: logging.LogRecord) -> str:
        out = {
            "at": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(r.created)),
            "level": r.levelname.lower(),
            "where": r.name,
            "what": r.getMessage(),
        }
        if r.exc_info:
            out["trace"] = self.formatException(r.exc_info)
        return json.dumps(out, ensure_ascii=False)


def _logs(folder: Path, name: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    h = RotatingFileHandler(folder / name, maxBytes=2_000_000, backupCount=5, encoding="utf-8", delay=True)
    h.setFormatter(_Lines())
    logging.basicConfig(level=logging.INFO, handlers=[h], force=True)


def start(place: Place, open_browser: bool = True) -> int:
    ws = Workspace(place)
    lock = WriterLock(place.records / "running.lock", "The program")
    try:
        lock.acquire()
    except FileBusy:
        return _already(place, open_browser)
    try:
        return _run(place, ws, open_browser)
    finally:
        lock.release()


def _run(place: Place, ws: Workspace, open_browser: bool) -> int:
    if place.practice:
        ws.start_anew()
    ws.back_up()  # makes the records if there are none, checks every row, and keeps a copy
    jobs = Jobs(place.root)
    follower = replay(ws) if place.replay else practice(ws) if place.practice else Follower(ws)
    server = _server(ws.choices.port + place.practice + place.replay, Pages(ws, jobs, follower.board, follower.chart))
    (place.records / "address.txt").write_text(server.address, encoding="utf-8")
    log.info("started version %s at %s", __version__, server.address)
    print(f"\n  Intraday Truth Checker {__version__}{_kind(place)}\n")
    print(f"  The pages are here:  {server.address}")
    print("  Leave this window open. Close it to stop the program. Your records are safe at any moment.\n", flush=True)
    follower.start()
    if open_browser:
        webbrowser.open(server.address)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("  Stopping.")
    finally:
        follower.close()
        jobs.close()
        server.server_close()
        follower.join(10)
        log.info("stopped")
    return 0


def _kind(place: Place) -> str:
    if place.replay:
        return ", replay of the last real session"
    return ", practice day with invented prices" if place.practice else ""


def _server(port: int, pages: Pages) -> Server:
    """The port of the settings, or one of the next ten if another program has it."""
    for k in range(11):
        with contextlib.suppress(OSError):
            return Server(port + k, pages)
    raise TruthError(
        f"the ports {port} to {port + 10} are all in use by other programs; choose another one in config/my_settings.yaml"
    )


def _already(place: Place, open_browser: bool) -> int:
    """A second start shows the pages of the first one."""
    print("  The program is running already in another window.")
    with contextlib.suppress(OSError, ValueError):
        address = (place.records / "address.txt").read_text(encoding="utf-8").strip()
        if address.startswith("http://127.0.0.1:"):
            with urllib.request.urlopen(address + "api/state", timeout=5) as r:  # noqa: S310 - our own address on this PC
                r.read()
            print(f"  Its pages are here:  {address}")
            if open_browser:
                webbrowser.open(address)
    return 0


def main(argv: list[str]) -> int:
    a = argparse.ArgumentParser(prog="truthchecker", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument(
        "command", nargs="?", default="start", choices=["start", "practice", "replay", "check", "pack", "adopt", "work"]
    )
    a.add_argument("rest", nargs="*")
    a.add_argument("--folder", type=Path, default=Path.cwd(), help="folder of the program")
    a.add_argument("--no-browser", action="store_true")
    x = a.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    root = x.folder.resolve()
    if not (root / "config" / "verdict.yaml").exists():
        print(f"This is not the folder of the program: {root}")
        return 2
    _logs(root / "logs", "work.log" if x.command == "work" else "truthchecker.log")
    try:
        match x.command:
            case "work":
                if not x.rest:
                    raise TruthError("name the kind of work")
                return work.main(root, x.rest[0], x.rest[1:])
            case "check":
                return pc.check(root)
            case "pack":
                print(f"  Packed: {pc.pack(root)}")
                return 0
            case "adopt":
                got = Workspace(Place(root)).history.adopt(Path(x.rest[0]) if x.rest else Path())
                print(f"  Taken over: {', '.join(got) or 'nothing'}")
                return 0
            case _:
                return start(Place(root, x.command in ("practice", "replay"), x.command == "replay"), not x.no_browser)
    except TruthError as exc:
        log.exception("stopped by a known problem")
        print(f"\n  {exc}\n")
        return 1
    except Exception:
        log.exception("stopped by an unexpected error")
        print("\n  Something unexpected happened. Double-click SEND_HELP and send the file it makes to whoever helps you.\n")
        return 1


__all__ = ["main"]
