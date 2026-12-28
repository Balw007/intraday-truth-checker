"""Two exchanges for evenings and weekends when the real one is closed: an invented one, whose prices mean nothing, and the replay
of a real day that is over."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import replace
from datetime import date, datetime, timedelta

import numpy as np

from truthchecker.core.actions import Actions
from truthchecker.core.errors import DataError
from truthchecker.core.universe import Universe
from truthchecker.data.history import Pieces
from truthchecker.data.markets import as_raw, invent, minutes_of
from truthchecker.data.raw import Raw, empty, joined
from truthchecker.data.tables import Tables
from truthchecker.live.runner import LOOK_BACK, Clock, Live
from truthchecker.live.today import World


class PracticeClock(Clock):
    """Time passes only while the program waits, `speed` times as fast as in reality. Working takes no time at all."""

    def __init__(self, start: datetime, speed: float = float("inf"), sleep: Callable[[float], None] = time.sleep):
        self.t, self.speed, self._sleep = start, speed, sleep

    def now(self) -> datetime:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.t += timedelta(seconds=seconds)
        if self.speed != float("inf"):
            self._sleep(seconds / self.speed)


class PracticeExchange:
    """Knows every day, but only tells what has happened by now. The newest minute is still running."""

    name = "invented"

    def __init__(self, t: Tables, clock: Clock):
        self.t, self.clock = t, clock
        self._minutes: dict[tuple[str, date], Raw] = {}

    def minutes(self, symbol: str, day: date) -> Raw:
        if (symbol, day) not in self._minutes:
            there = day in self.t.days
            self._minutes[symbol, day] = minutes_of(self.t, symbol, self.t.days.index(day)) if there else empty(symbol, 1)
        return self._minutes[symbol, day]

    def history(self, symbol: str, first: date, last: date, minutes: int) -> tuple[Raw, Pieces]:
        if minutes != 1:
            return as_raw(self.t, symbol).between(first, last), Pieces(1, 0)
        whole = empty(symbol, 1)
        for d in self.t.days:
            if first <= d <= last:
                whole = joined(whole, self.minutes(symbol, d))
        return whole, Pieces(1, 0)

    def today(self, symbol: str, minutes: int = 1) -> Raw:
        now = self.clock.now()
        whole = self.minutes(symbol, now.date())
        known = whole.take(whole.minute <= now.hour * 60 + now.minute)
        if len(known):  # the running minute is not finished: its last price is a guess
            close = known.close.copy()
            close[-1] = known.open[-1]
            known = replace(known, close=close)
        return known


class Replay:
    """A real day that is over, told minute by minute. Like the real service it leaves out the running minute."""

    def __init__(self, source: Live, day: date, clock: Clock):
        self.source, self.day, self.clock, self.name = source, day, clock, source.name
        self._minutes: dict[str, Raw] = {}

    def history(self, symbol: str, first: date, last: date, minutes: int) -> tuple[Raw, Pieces]:
        return self.source.history(symbol, first, last, minutes)

    def minutes(self, symbol: str) -> Raw:
        """Until the next morning the service has the day only as the running one."""
        if symbol not in self._minutes:
            got = self.source.history(symbol, self.day, self.day, 1)[0]
            got = got if len(got) else self.source.today(symbol).between(self.day, self.day)
            if not len(got):
                raise DataError(f"{symbol}: the service has no prices of {self.day}")
            self._minutes[symbol] = got
        return self._minutes[symbol]

    def today(self, symbol: str, minutes: int = 1) -> Raw:
        now, whole = self.clock.now(), self.minutes(symbol)
        return whole.take(whole.minute < now.hour * 60 + now.minute)


def practice_market(world: World, today: date, stocks: int = 12, seed: int = 7) -> tuple[World, Tables]:
    """Invented shares with a past long enough for all measurements, and a world that knows them."""
    t = invent(tuple(world.calendar.full_days(today - timedelta(days=LOOK_BACK + 20), today)), stocks, seed, bar_bps=20)
    t = replace(t, step=np.full(t.fault.shape, 0.05))
    known = Universe.always(t.symbols)
    industry = dict(zip(t.symbols, t.industry, strict=True))
    known = replace(known, stocks={k: replace(v, industry=industry[k]) for k, v in known.stocks.items()})
    return replace(world, universe=known, actions=Actions.none(list(t.symbols))), t


__all__ = ["PracticeClock", "PracticeExchange", "Replay", "practice_market"]
