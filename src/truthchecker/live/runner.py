"""The loop that follows the exchange. It fetches prices, asks `today` what the pretend accounts did, and writes it down.

After every five-minute bar:
    ask for the one-minute prices until every stock has a finished bar, at most 45 seconds
    work the day out from its first bar
    write the step down, and only then go on
Orders count only if this took less than 55 seconds, because they are filled at the price one minute after the end of the bar.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from truthchecker.core.errors import DataError, TruthError
from truthchecker.core.hashing import digest
from truthchecker.core.sessions import BAR_MIN, FULL, OPEN_MIN, SLOTS
from truthchecker.data import checks
from truthchecker.data.history import History, Source
from truthchecker.data.raw import Raw
from truthchecker.data.tables import Tables, build_tables
from truthchecker.live.record import Days
from truthchecker.live.seen import Seen
from truthchecker.live.today import SLOW, AccountDay, Pretend, World, assumed_delay, day_tables, decisions, picture, step
from truthchecker.rules.spec import Strategy

IST = timedelta(hours=5, minutes=30)
POLL, WAIT = 6.0, 45.0  # seconds
LOOK_BACK = 200  # days of history for the measurements and the rules
THREADS = 8
CLOCK_JUMP = 2.0  # seconds
ASK_AGAIN = 60.0  # seconds
FACTS = ("order", "filled")  # events that cannot be taken back


class Live(Source, Protocol):
    def today(self, symbol: str, minutes: int = 1) -> Raw: ...


class Clock:
    """Indian time by the clock of the price service, so that a wrong clock in the PC does no harm. If the PC's clock is set anew, or
    the PC was asleep, its time no longer fits the seconds that have passed, and the service is asked again."""

    def __init__(self, offset: Callable[[], float | None] = lambda: 0.0):
        """`offset` gives the seconds to add to the PC's clock, or None if the service did not answer."""
        self._ask, self.offset, self._apart = offset, 0.0, time.time() - time.monotonic()
        self._again: float | None = None  # when to ask once more
        self._measure()

    def _measure(self) -> None:
        apart = time.time() - time.monotonic()
        told = self._ask()
        # Without an answer the clock is taken to have been set by as much as it jumped, until the service says so itself.
        self.offset = self.offset - (apart - self._apart) if told is None else told
        self._again = time.monotonic() + ASK_AGAIN if told is None else None
        self._apart = apart

    def now(self) -> datetime:
        jumped = abs(time.time() - time.monotonic() - self._apart) > CLOCK_JUMP
        if jumped or (self._again is not None and time.monotonic() >= self._again):
            self._measure()
        return datetime.fromtimestamp(time.time() + self.offset, UTC).replace(tzinfo=None) + IST

    def sleep(self, seconds: float) -> None:
        time.sleep(seconds)


@dataclass
class Board:
    """What the screen shows. One thread writes, others read copies."""

    state: dict[str, Any] = field(default_factory=lambda: {"status": "starting", "accounts": [], "problems": []})
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def show(self, **changes: Any) -> None:
        with self._lock:
            self.state = {**self.state, **changes}

    def read(self) -> dict[str, Any]:
        with self._lock:
            return dict(self.state)


class Runner:
    def __init__(
        self, world: World, history: History, source: Live, days: Days, folder: Path, accounts: Sequence[Pretend], symbols: Sequence[str],
        clock: Clock, board: Board | None = None, software: Mapping[str, str] | None = None, keep_awake: Callable[[], None] = lambda: None,
    ):  # fmt: skip
        self.world, self.settings = world, world  # the one of the day at hand, and the one of today's settings
        self.history, self.source, self.days, self.folder = history, source, days, folder
        self.planned = tuple(accounts)  # those of the next new day
        self.accounts, self.symbols, self.clock = self.planned, tuple(sorted(symbols)), clock
        self.board, self.software, self.keep_awake = board or Board(), dict(software or {}), keep_awake
        self.stop = threading.Event()

    # --- before the first bar --------------------------------------------------------------------

    def _together(self, work: Callable[[str], Any], symbols: Sequence[str]) -> dict[str, Any]:
        """Do something for every stock at once. An error becomes the result of that stock."""

        def one(s: str) -> Any:
            try:
                return work(s)
            except TruthError as exc:
                return exc

        with ThreadPoolExecutor(THREADS) as pool:
            return dict(zip(symbols, pool.map(one, symbols), strict=True))

    def prepare(self, today: date) -> tuple[dict[str, Raw], dict[str, str]]:
        """Price history up to yesterday, and the stocks nobody can trust today with the reason. After a restart on the same day
        nothing is downloaded, so that the measurements stay those of the morning."""
        first, last = today - timedelta(days=LOOK_BACK), today - timedelta(days=1)
        done = 0

        def update(s: str) -> str:
            nonlocal done
            out = self.history.refresh(self.source, s, 5, first, last)
            done += 1
            self.board.show(status=f"fetching earlier prices, {done} of {len(self.symbols)} shares")
            return out

        fresh = self._together(update, self.symbols) if self.days.opened(today) is None else {}
        blocked = {s: str(r) for s, r in fresh.items() if isinstance(r, TruthError)}
        raws = {}
        for s in self.symbols:
            try:
                old = self.history.have(s, 5)
            except TruthError as exc:
                blocked[s], old = str(exc), None
            if old is None or not len(old):
                blocked.setdefault(s, "no earlier prices")
            else:
                raws[s] = old.between(first, last)
        if raws:
            w = self.world
            t = build_tables(raws, w.calendar, w.universe, w.actions, w.ticks, first, last)
            for p in checks.check_history(t, self.world.actions):
                recent = not p.days or (today - p.days[0]).days <= 60
                if p.level == "block" and recent:
                    blocked.setdefault(p.symbol, p.what)
        return raws, blocked

    # --- the day ---------------------------------------------------------------------------------

    def not_followed(self, today: date) -> str | None:
        """Why there is nothing to follow on a day: closed, or one of the short special sessions."""
        s = self.world.calendar.session(today)
        if s is None:
            return self.world.calendar.why_closed(today) or "closed"
        return None if s.kind == FULL else s.note

    def _seconds_after(self, today: date, bar: int) -> float:
        """Seconds since the end of a bar."""
        end = datetime(today.year, today.month, today.day) + timedelta(minutes=OPEN_MIN + BAR_MIN * (bar + 1))
        return (self.clock.now() - end).total_seconds()

    def _minute(self, today: date) -> int:
        """The running minute, counted from the open."""
        return int(self._seconds_after(today, -1) // 60)

    def _rest(self, seconds: float) -> None:
        while seconds > 0 and not self.stop.is_set():
            self.keep_awake()
            self.clock.sleep(min(seconds, 5.0))
            seconds -= 5.0

    def _poll(self, today: date, seen: Seen, bar: int, symbols: Sequence[str]) -> list[str]:
        """Fetch until every stock has finished this bar or patience ends. Returns the stocks that came too late."""
        while True:
            open_ = [s for s in symbols if seen.complete()[seen.symbols.index(s)] <= bar]
            if not open_:
                return []
            for s, got in self._together(self.source.today, open_).items():
                if isinstance(got, Raw):
                    seen.add(s, got, self._minute(today))
            left = [s for s in open_ if seen.complete()[seen.symbols.index(s)] <= bar]
            if not left or self._seconds_after(today, bar) > WAIT or self.stop.is_set():
                return left
            self.board.show(status=f"waiting for the prices of {len(left)} shares")
            self._rest(POLL)

    def run_day(self, today: date) -> str:
        """Follow one session to its end. Returns why it ended."""
        why = self.not_followed(today)
        if why:
            return why
        raws, blocked = self.prepare(today)
        if not raws:
            raise DataError("there are no prices to work with: " + "; ".join(sorted(set(blocked.values()))))
        self.days.open(today, self.planned, sorted(raws), blocked, self.software, _digest(raws), self.settings.terms())
        started = self.days.opened(today)
        assert started is not None
        symbols = tuple(started.body["stocks"])  # after a restart the shares, accounts and settings of the morning go on
        self.world = self.settings.under(started.body["terms"])
        if missing := sorted(set(symbols) - set(raws)):
            raise DataError(f"this day cannot go on without the earlier prices of {', '.join(missing)}")
        self.accounts = tuple(self.accounts_of(started.body))
        seen = Seen(self.folder, today, symbols)
        blocked = started.body["blocked"]
        self.board.show(
            day=today.isoformat(), stocks=len(symbols), blocked=blocked, status="waiting for the first bar", problems=[]
        )
        done = max((int(r.body["bar"]) for r in self.days.steps(today)), default=-1)
        for bar in range(done + 1, self._bars(today)):
            wait = -self._seconds_after(today, bar)
            if wait > 0:
                self._rest(wait + 3)
            if self.stop.is_set():
                return "stopped"
            if self._seconds_after(today, bar) > SLOW:  # the program was not running then, or it is far behind
                continue
            self._step(today, seen, raws, blocked, bar)
        return self._finish(today, seen, raws, blocked)

    def _bars(self, day: date) -> int:
        """Number of bars with ordinary trading. In the second half of 2026 the closing auction took the last three."""
        return sum(role == "trade" for role in self.world.calendar.minutes(day).values())

    def _step(self, today: date, seen: Seen, raws: Mapping[str, Raw], blocked: Mapping[str, str], bar: int) -> None:
        late = self._poll(today, seen, bar, [s for s in seen.symbols if s not in blocked])
        in_time, off = self.days.presence(today, seen.symbols, SLOW)
        off[bar] = False
        in_time[:, bar] = [s not in late for s in seen.symbols]
        states, t = self._work(today, seen, raws, blocked, in_time, off, bar + 1, bar)
        seconds = self._seconds_after(today, bar)
        if seconds > SLOW:  # too slow after all: nothing can be decided at this bar any more
            in_time[:, bar] = False
            states, t = self._work(today, seen, raws, blocked, in_time, off, bar + 1, bar + 1)
        seen.save()
        self.days.step(today, bar, seconds, late, self._news(today, states))
        self._show(states, t, bar + 1, late)

    def _work(
        self, today: date, seen: Seen, raws: Mapping[str, Raw], blocked: Mapping[str, str], in_time: Any, off: Any, bars: int, over: int
    ) -> tuple[dict[str, AccountDay], Tables]:  # fmt: skip
        """The day up to bar `bars`. At bars before `over` everything is decided and on record."""
        first = today - timedelta(days=LOOK_BACK)
        t = day_tables(self.world, raws, {s: seen.raw(s, bars) for s in raws}, first, today)
        a = np.zeros_like(in_time)
        order, there = [t.symbols.index(s) for s in seen.symbols], np.zeros(len(t.symbols), np.int64)
        a[order], there[order] = in_time, seen.complete()
        known = self.days.known(today)
        decided = {x.id: decisions(known.get(x.id, []), t.symbols, over, there) for x in self.accounts}
        return step(self.world, t, self.accounts, a, off, bars, tuple(blocked), decided), t

    def _news(self, today: date, states: Mapping[str, AccountDay]) -> dict[str, list[dict[str, Any]]]:
        """Events that are not on record yet. Those of earlier bars belong to shares whose prices came late."""
        known, out = self.days.known(today), {}
        for k, s in states.items():
            old = known.get(k, [])
            out[k] = [e for e in s.events if e not in old]
        return out

    def _show(self, states: Mapping[str, AccountDay], t: Tables, bars: int, late: Sequence[str]) -> None:
        capital = self.world.limits.capital
        rows = [picture(t, a, states[a.id], bars, capital) for a in self.accounts]
        problems = [f"{len(late)} shares came too late: {', '.join(late[:5])}"] if late else []
        if self.days.chain.copy_problem:
            problems.append(self.days.chain.copy_problem)
        self.board.show(
            accounts=rows,
            bars=bars,
            status="following the exchange",
            problems=problems,
            updated=self.clock.now().isoformat(timespec="seconds"),
        )

    def _finish(self, today: date, seen: Seen, raws: Mapping[str, Raw], blocked: Mapping[str, str]) -> str:
        """After the close: the last minutes, and the result of the day."""
        wait = 60 - self._seconds_after(today, SLOTS - 1)
        if wait > 0:
            self._rest(wait)
        if self.stop.is_set():
            return "stopped"
        for s, got in self._together(self.source.today, [s for s in seen.symbols if s not in blocked]).items():
            if isinstance(got, Raw):
                seen.add(s, got, self._minute(today))
        seen.finish()
        seen.save()
        self._close(today, seen, raws, blocked)
        return "closed for today"

    def _close(self, day: date, seen: Seen, raws: Mapping[str, Raw], blocked: Mapping[str, str], note: str = "") -> None:
        in_time, off = self.days.presence(day, seen.symbols, SLOW)
        states, t = self._work(day, seen, raws, blocked, in_time, off, SLOTS, SLOTS)
        self._show(states, t, SLOTS, ())
        gone = sum(
            len([e for e in old if e["what"] in FACTS and e not in states[k].events]) for k, old in self.days.known(day).items()
        )
        delay, capital = assumed_delay(self.world, t), self.world.limits.capital
        row = self.days.opened(day)
        changed = (
            "the earlier prices were changed after the morning" if row and row.body["earlier_prices"] != _digest(raws) else ""
        )
        other = row is not None and row.body["software"].get("tables", "") != self.software.get("tables", "")
        moved = "rates or tables were changed after the morning" if other else ""
        lost = (
            f"{gone} orders or fills on record could not be worked out again, because prices or tables were changed"
            if gone
            else ""
        )
        note = "; ".join(x for x in (note, changed, moved, lost) if x)
        self.days.close(day, [picture(t, a, states[a.id], SLOTS, capital, delay) for a in self.accounts], note)
        self.board.show(status="closed for today")

    # --- the morning after -----------------------------------------------------------------------

    def _minutes(self, day: date, symbols: Sequence[str]) -> dict[str, Raw]:
        """Final one-minute prices of an earlier day, or nothing if the service does not have them for most of the stocks yet."""
        got = self._together(lambda s: self.source.history(s, day, day, 1)[0], symbols)
        there = {s: r for s, r in got.items() if isinstance(r, Raw) and len(r)}
        return there if len(there) >= len(symbols) / 2 else {}

    def _before(self, day: date, symbols: Sequence[str]) -> dict[str, Raw]:
        """Saved five-minute prices up to the evening before a day."""
        first, last = day - timedelta(days=LOOK_BACK), day - timedelta(days=1)
        return {s: r.between(first, last) for s in symbols if (r := self.history.have(s, 5)) is not None}

    def finish_broken_days(self, today: date) -> list[date]:
        """A day that broke off, because the PC was switched off, must not vanish. The minutes nobody saw come from the final prices of
        the service. No trade is started in them, but open positions go on to their stop, their target or the end of the day."""
        done = []
        for day in self.days.days():
            row = self.days.opened(day)
            assert row is not None
            if day >= today or self.days.closed(day) is not None:
                continue
            symbols = tuple(row.body["stocks"])
            minutes, raws = self._minutes(day, symbols), self._before(day, symbols)
            if not minutes or set(raws) != set(symbols):
                continue  # not there yet; tried again at the next start
            seen = Seen(self.folder, day, symbols)
            for s, raw in minutes.items():
                seen.add(s, raw)
            seen.finish()
            seen.save()
            last = max((int(r.body["bar"]) for r in self.days.steps(day)), default=-1)
            self.accounts, self.world = tuple(self.accounts_of(row.body)), self.settings.under(row.body["terms"])
            self._close(day, seen, raws, row.body["blocked"], f"broke off after bar {last + 1} of {self._bars(day)}")
            done.append(day)
        return done

    def check_past_days(self, today: date) -> list[date]:
        """Work out every recorded day again from the final prices of the service, with the same bars missed as then."""
        done = []
        for day in self.days.days():
            if day >= today or self.days.closed(day) is None or self.days.was_checked(day):
                continue
            row = self.days.opened(day)
            assert row is not None
            symbols, self.world = tuple(row.body["stocks"]), self.settings.under(row.body["terms"])
            minutes, raws = self._minutes(day, symbols), self._before(day, symbols)
            if not minutes:
                continue  # not there yet; tried again at the next start
            t = day_tables(self.world, raws, minutes, day - timedelta(days=LOOK_BACK), day)
            in_time, off = self.days.presence(day, symbols, SLOW)
            a = np.zeros_like(in_time)
            a[[t.symbols.index(s) for s in symbols]] = in_time
            closed = self.days.closed(day)
            assert closed is not None
            states = step(self.world, t, self.accounts_of(row.body), a, off, SLOTS, tuple(row.body["blocked"]))
            before = {x["id"]: float(x["net"]) for x in closed.body["accounts"]}
            now = {k: round(sum(x.net for x in s.session.trades), 2) for k, s in states.items()}
            self.days.checked(day, {"as_recorded": before, "from_final_prices": now, "stocks_with_final_prices": len(minutes)})
            done.append(day)
        return done

    def accounts_of(self, opened: Mapping[str, Any]) -> list[Pretend]:
        """The accounts as they were on a recorded day, read from the record itself."""
        return [Pretend(a["id"], a["title"], a["status"], Strategy(a["text"]), a["values"]) for a in opened["accounts"]]


def _digest(raws: Mapping[str, Raw]) -> str:
    return digest({s: r.fingerprint() for s, r in raws.items()})[:16]


__all__ = ["Board", "Clock", "Live", "Runner"]
