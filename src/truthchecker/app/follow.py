"""Follows the exchange for as long as the window is open: earlier days are finished and checked in the morning, then the session is
followed bar by bar, then the program waits for the next one. Whatever goes wrong is shown and tried again a minute later."""

from __future__ import annotations

import logging
import sys
import threading
import time
from collections.abc import Callable
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from truthchecker.app.place import Place
from truthchecker.app.workspace import Workspace
from truthchecker.core.errors import DataError, TruthError
from truthchecker.core.hashing import digest_tree
from truthchecker.core.sessions import BAR_MIN, OPEN_MIN, SLOTS
from truthchecker.core.settings import show_clock
from truthchecker.data.raw import Raw
from truthchecker.data.upstream import Upstox
from truthchecker.live import runner as runner_module
from truthchecker.live.practice import PracticeClock, PracticeExchange, Replay, practice_market
from truthchecker.live.record import Days
from truthchecker.live.runner import Board, Clock, Live, Runner
from truthchecker.research.experiment import software

log = logging.getLogger("live")
EARLY = 8 * 60 + 45  # the morning's work starts at 08:45
CLOSE = 15 * 60 + 30
AGAIN = 60.0  # seconds after an error
PRACTICE_SPEED = 120.0
FRESH = 12.0  # seconds until the chart asks for new prices of its share
SETTLED = 15  # minutes after the close until a day can be replayed


def keep_awake() -> None:
    """Tell Windows that somebody is working, so that it does not go to sleep in the middle of a session. The screen may turn off."""
    if sys.platform == "win32":
        import ctypes

        ctypes.windll.kernel32.SetThreadExecutionState(0x00000001)  # ES_SYSTEM_REQUIRED


class Follower(threading.Thread):
    def __init__(self, ws: Workspace, source: Live | None = None, clock: Clock | None = None):
        super().__init__(name="live", daemon=True)
        self.ws, self.board = ws, Board()
        self._source, self._clock = source, clock
        self._stop_now = threading.Event()
        self.runner: Runner | None = None
        self._charts: dict[str, tuple[float, dict[str, Any]]] = {}  # share, when it was asked for, and what came
        self._chart_lock = threading.Lock()

    def close(self) -> None:
        self._stop_now.set()
        if self.runner is not None:
            self.runner.stop.set()

    def chart(self, symbol: str) -> dict[str, Any]:
        """The running day of one share for the screen, up to the newest minute the service tells. Only for looking at: the accounts
        decide on their own prices, which are fetched and kept apart from these."""
        runner = self.runner
        if runner is None or not symbol:
            return {"shares": list(runner.symbols) if runner else []}
        if symbol not in runner.symbols:
            raise DataError(f"{symbol} is not one of the shares that are followed")
        with self._chart_lock:  # two open windows ask only once
            asked, old = self._charts.get(symbol, (float("-inf"), {"bars": []}))
            if self.ws.place.practice or time.monotonic() - asked >= FRESH:
                try:
                    old = {**candles(runner.source.today(symbol)), "problem": None}
                except TruthError as exc:
                    old = {**old, "problem": str(exc)}
                self._charts[symbol] = time.monotonic(), old
        return {**old, "stock": symbol, "shares": list(runner.symbols)}

    def run(self) -> None:
        days: Days | None = None
        while not self._stop_now.is_set():
            try:
                days = days or self.ws.days()  # opened in this thread and kept
                self._round(days)
            except TruthError as exc:
                log.warning("%s", exc)
                self.board.show(status="trying again in a minute", problems=[str(exc)])
                self._stop_now.wait(AGAIN)
            except Exception:  # shown and logged in full, and the loop goes on
                log.exception("the live part ran into an error")
                self.board.show(
                    status="trying again in a minute", problems=["Something unexpected happened. It is in logs/truthchecker.log."]
                )
                self._stop_now.wait(AGAIN)
        if days is not None:
            days.chain.close()  # Windows does not delete or replace a file that is open

    def _round(self, days: Days) -> None:
        """One day, or the wait for the next one."""
        ws = self.ws
        source = self._source or Upstox()
        self.board.show(status="asking the price service for the time")
        clock = self._clock or Clock(lambda: _offset(source))
        now = clock.now()
        today = now.date()
        problems: list[str] = []
        accounts = ws.accounts(problems.append)
        world = ws.world()
        symbols = [s for s in world.universe.on(today) if world.actions.known(s)]
        runner = Runner(
            world,
            ws.history,
            source,
            days,
            ws.place.records / "seen",
            accounts,
            symbols,
            clock,
            self.board,
            {**software(), "live": digest_tree(Path(runner_module.__file__).parent, (".py",))[:16], "tables": ws.tables()},
            keep_awake,
        )
        self.runner = runner
        self.board.show(
            following=[{"id": a.id, "title": a.title, "status": a.status} for a in accounts], problems=problems, clock_offset=getattr(clock, "offset", 0.0),
            practice=ws.place.practice,
        )  # fmt: skip
        if not accounts:
            self.board.show(status="no strategy is being followed; choose some on the page Settings")
            self._wait(clock, lambda: bool(ws.accounts()))  # a forward test may have been planned meanwhile
            return
        self.board.show(status="looking after earlier days")
        runner.finish_broken_days(today)
        runner.check_past_days(today)
        if days.closed(today) is not None:
            why = "closed for today"
        elif reason := runner.not_followed(today):
            why = reason
        elif now.hour * 60 + now.minute >= CLOSE and days.opened(today) is None:
            why = "the exchange has closed"
        elif self._sleep_until(clock, _at(today, EARLY), "the exchange opens at 09:15"):
            why = runner.run_day(today)
            days.chain.back_up(ws.place.records / "backup", today)
        else:
            return
        if self._stop_now.is_set():
            return
        following = ws.calendar.next_full_day(today)
        if ws.place.practice:
            again = "start it again to see it once more" if ws.place.replay else "start it again for another one"
            self.board.show(status=f"the {'replay' if ws.place.replay else 'practice day'} is over; {again}")
            self._stop_now.wait()
        elif following is None:
            self.board.show(status="the calendar ends here; the program needs the holidays of next year")
            self._stop_now.wait(3600)
        else:
            self._sleep_until(clock, _at(following, EARLY), f"{why}; next session on {following:%A, %d %B}")

    def _sleep_until(self, clock: Clock, when: datetime, status: str) -> bool:
        """Sleeps in short pieces, because a PC that was asleep itself wakes up at any time. True when the time has come."""
        self.board.show(status=status, waiting_until=when.isoformat(timespec="minutes"))
        while (left := (when - clock.now()).total_seconds()) > 0:
            if self._stop_now.is_set():
                return False
            if isinstance(clock, PracticeClock):
                clock.sleep(min(left, 60.0))
            else:
                self._stop_now.wait(min(left, 30.0))
        self.board.show(waiting_until=None)
        return not self._stop_now.is_set()

    def _wait(self, clock: Clock, ready: Callable[[], bool]) -> None:
        while not ready() and not self._stop_now.is_set():
            self._stop_now.wait(5.0)


def practice(ws: Workspace, stocks: int = 12, speed: float = PRACTICE_SPEED, seed: int | None = None) -> Follower:
    """The same loop on an invented exchange, a minute in a second, starting on the morning of the last session before now."""
    today = max(d for d in ws.calendar.full_days(date.today() - timedelta(days=10), date.today()))
    world, t = practice_market(ws.world(), today, stocks, seed=int(time.time()) % 100_000 if seed is None else seed)
    clock = PracticeClock(_at(today, EARLY), speed)
    ws.world = lambda: world  # type: ignore[method-assign]
    return Follower(ws, PracticeExchange(t, clock), clock)


def candles(raw: Raw) -> dict[str, Any]:
    """One-minute prices as five-minute bars: [bar, open, high, low, close]. The last one may still be running."""
    raw = raw.take(raw.day == raw.day.max()) if len(raw) else raw
    raw = raw.take((raw.minute >= OPEN_MIN) & (raw.minute < OPEN_MIN + SLOTS * BAR_MIN))
    if not len(raw):
        return {"bars": []}
    slot = (raw.minute - OPEN_MIN) // BAR_MIN
    bars = []
    for k in np.unique(slot).tolist():
        x = raw.take(slot == k)
        bars.append([k, float(x.open[0]), float(x.high.max()), float(x.low.min()), float(x.close[-1])])
    return {"bars": bars, "day": date.fromordinal(int(raw.day[-1])).isoformat(), "until": show_clock(int(raw.minute[-1]) + 1)}


def last_real_day(ws: Workspace, now: datetime) -> date:
    """The newest full session that is over. Days up to the end of the locked part cannot be replayed."""
    first = ws.plan.forward_from
    for d in reversed(ws.calendar.full_days(first, now.date()) if now.date() >= first else []):
        if d < now.date() or now.hour * 60 + now.minute >= CLOSE + SETTLED:
            return d
    raise DataError(f"there is no day to replay yet: it must be over, and days before {first:%d %B %Y} are locked")


def replay(ws: Workspace, source: Live | None = None, speed: float = PRACTICE_SPEED, now: datetime | None = None) -> Follower:
    """The same loop on the real prices of the last session, with the accounts and settings of the real program."""
    source = source or Upstox()
    day = last_real_day(ws, now or Clock(lambda: _offset(source)).now())
    clock, real = PracticeClock(_at(day, EARLY), speed), Workspace(Place(ws.place.root))
    ws.accounts, ws.world = real.accounts, real.world  # type: ignore[method-assign]
    return Follower(ws, Replay(source, day, clock), clock)


def _offset(source: Live) -> float | None:
    """How far this PC's clock is from the time the price service sends with its answers."""
    if isinstance(source, Upstox):
        return source.clock_offset if source.measure_clock() else None
    return 0.0


def _at(day: date, minute: int) -> datetime:
    return datetime(day.year, day.month, day.day) + timedelta(minutes=minute)


__all__ = ["Follower", "candles", "keep_awake", "last_real_day", "practice", "replay"]
