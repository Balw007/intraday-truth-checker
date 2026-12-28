"""One piece of heavy work at a time, in a process of its own with low priority."""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

import truthchecker
from truthchecker.app.work import KINDS
from truthchecker.core.errors import TruthError

log = logging.getLogger("jobs")
TITLES = {
    "test": "Testing a strategy", "look": "Results by kind of day", "joint": "Several strategies in one account", "prices": "Downloading prices",
    "holdout": "Opening the locked year", "plan_ahead": "Planning the forward test", "end_ahead": "Ending the forward test",
    "selfcheck": "The program checks itself", "verify": "Checking all records",
}  # fmt: skip


class Busy(TruthError):
    """Something is running already."""


class Jobs:
    def __init__(self, root: Path):
        self.root = root
        self._lock = threading.Lock()
        self._process: subprocess.Popen[str] | None = None
        self._state: dict[str, Any] = {"state": "idle"}
        self._n = 0

    def now(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def _set(self, **changes: Any) -> None:
        with self._lock:
            self._state = {**self._state, **changes}

    def start(self, kind: str, *arguments: str) -> dict[str, Any]:
        if kind not in KINDS:
            raise TruthError(f"there is no work called {kind}")
        with self._lock:
            if self._state["state"] == "running":
                raise Busy("something is running already; wait for it or cancel it")
            command = [sys.executable, "-m", "truthchecker", "work", kind, *arguments]
            env = {
                **os.environ,
                "PYTHONPATH": str(Path(truthchecker.__file__).resolve().parents[1]),
            }  # however this one was started
            low = 0
            if sys.platform == "win32":
                low = subprocess.BELOW_NORMAL_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW
            self._process = subprocess.Popen(  # noqa: S603 - our own program with checked arguments, no shell
                command, cwd=self.root, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                encoding="utf-8", creationflags=low,
            )  # fmt: skip
            self._n += 1
            self._state = {
                "n": self._n, "kind": kind, "title": TITLES[kind], "about": list(arguments), "state": "running", "part": 0.0, "text": "starting",
                "started": datetime.now().isoformat(timespec="seconds"), "ended": None, "done": None, "error": None,
            }  # fmt: skip
        threading.Thread(target=self._follow, args=(self._process,), daemon=True).start()
        return self.now()

    def _follow(self, p: subprocess.Popen[str]) -> None:
        errors: list[str] = []
        reader = threading.Thread(target=lambda: errors.extend(p.stderr or ()), daemon=True)
        reader.start()
        done: Any = None
        error: str | None = None
        for line in p.stdout or ():
            try:
                x = json.loads(line)
            except ValueError:
                errors.append(line)
                continue
            if "part" in x:
                part = self.now()["part"] if x["part"] < 0 else min(max(float(x["part"]), 0.0), 1.0)
                self._set(part=part, text=str(x["text"]))
            done, error = x.get("done", done), x.get("error", error)
        code = p.wait()
        reader.join(5)
        ended = datetime.now().isoformat(timespec="seconds")
        if self.now()["state"] == "cancelling":
            self._set(state="cancelled", ended=ended, text="cancelled")
        elif done is not None and code == 0:
            self._set(state="done", ended=ended, part=1.0, text="done", done=done)
        else:
            if errors:
                log.error("work ended with code %s: %s", code, "".join(errors)[-4000:])
            self._set(state="failed", ended=ended, error=error or "The work broke off. The reason is in logs/truthchecker.log.")

    def cancel(self) -> None:
        """What was tried stays on record and counts as tried."""
        with self._lock:
            if self._state["state"] != "running" or self._process is None:
                return
            self._state = {**self._state, "state": "cancelling", "text": "stopping"}
            self._process.terminate()

    def close(self) -> None:
        self.cancel()


__all__ = ["TITLES", "Busy", "Jobs"]
