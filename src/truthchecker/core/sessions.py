"""When the exchange trades. The only place that knows about days and times of the session."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

import numpy as np

from truthchecker.core.errors import ConfigError, DataError
from truthchecker.core.settings import Clock, build, read_yaml

IST = "Asia/Kolkata"
OPEN_MIN, BAR_MIN, SLOTS = 555, 5, 75  # 09:15, five minutes, 75 bars up to 15:30
Kind = Literal["full", "short"]
FULL: Kind = "full"
SHORT: Kind = "short"


def minute_of(slot: int) -> int:
    """Start of a bar, in minutes since midnight."""
    return OPEN_MIN + slot * BAR_MIN


MINUTES = np.arange(SLOTS) * BAR_MIN + OPEN_MIN


@dataclass(frozen=True)
class Session:
    day: date
    kind: Kind
    close_min: int  # end of continuous trading in shares that have futures
    note: str = ""


@dataclass(frozen=True)
class _Special:
    kind: Literal["full", "short"]
    what: str
    parts: tuple[tuple[Clock, Clock], ...] = ()  # start and end of trading; only needed to recognise the bars


@dataclass(frozen=True)
class _Hours:
    start: date
    open: Clock
    close: Clock
    note: str = ""


@dataclass(frozen=True)
class _Source:
    status: Literal["VERIFIED", "SECONDARY", "UNVERIFIED"]
    url: str
    id: str = ""
    date: str = ""
    note: str = ""


@dataclass(frozen=True)
class _File:
    schema: int
    exchange: str
    timezone: str
    covers: tuple[date, date]
    checked_on: date
    sources: dict[str, _Source]
    holidays: dict[date, str]
    special_sessions: dict[date, _Special]
    continuous_trading: tuple[_Hours, ...]


class Calendar:
    """Every trading day in the period it covers. A day outside is refused, never guessed."""

    def __init__(self, f: _File):
        if f.schema != 2 or f.exchange != "NSE" or f.timezone != IST:
            raise ConfigError("the calendar must be schema 2, NSE, Asia/Kolkata")
        self.covers = f.covers
        self._holidays, self._special = f.holidays, f.special_sessions
        self._hours = sorted(f.continuous_trading, key=lambda h: h.start)
        self.sources = f.sources
        for d in f.holidays:
            if d.weekday() >= 5:
                raise ConfigError(f"holiday {d} is on a weekend")
        for d, s in f.special_sessions.items():
            if d.weekday() < 5 and d not in f.holidays:
                raise ConfigError(f"special session {d} is an ordinary weekday")
            if s.kind == SHORT and not s.parts and d <= f.checked_on:
                raise ConfigError(f"special session {d} has no hours")
        if not self._hours or self._hours[0].start > f.covers[0]:
            raise ConfigError("trading hours do not reach back to the first day")

    def _known(self, day: date) -> None:
        if not self.covers[0] <= day <= self.covers[1]:
            raise DataError(f"{day} is outside the calendar ({self.covers[0]} to {self.covers[1]})")

    def session(self, day: date) -> Session | None:
        """None if the market is closed."""
        self._known(day)
        close = [h for h in self._hours if h.start <= day][-1].close
        if day in self._special:
            s = self._special[day]
            return Session(day, s.kind, int(s.parts[-1][1]) if s.parts else int(close), s.what)
        if day.weekday() >= 5 or day in self._holidays:
            return None
        return Session(day, FULL, int(close))

    def why_closed(self, day: date) -> str | None:
        self._known(day)
        if self.session(day) is not None:
            return None
        return self._holidays.get(day, "weekend")

    def sessions(self, first: date, last: date) -> list[Session]:
        out, d = [], first
        while d <= last:
            s = self.session(d)
            if s is not None:
                out.append(s)
            d += timedelta(days=1)
        return out

    def full_days(self, first: date, last: date) -> list[date]:
        return [s.day for s in self.sessions(first, last) if s.kind == FULL]

    def next_full_day(self, after: date) -> date | None:
        """None if the calendar does not reach that far."""
        d = after + timedelta(days=1)
        while d <= self.covers[1]:
            s = self.session(d)
            if s is not None and s.kind == FULL:
                return d
            d += timedelta(days=1)
        return None

    def minutes(self, day: date) -> dict[int, str]:
        """Every bar the price source should have for a day, with its role: `trade` has trading, `quiet` is the change
        to the closing auction, `auction` holds its result."""
        s = self.session(day)
        if s is None:
            return {}
        if day in self._special and self._special[day].kind == SHORT:
            return {m: "trade" for a, b in self._special[day].parts for m in range(int(a), int(b), BAR_MIN)}
        out = {int(m): "trade" for m in MINUTES}
        if s.close_min < 930:  # auction inside the usual hours
            out |= dict.fromkeys(range(s.close_min, 925, BAR_MIN), "quiet") | {925: "auction"}
        elif day >= AUCTION_AFTER_CLOSE:
            out |= {930: "quiet", 935: "auction"}
        return out


AUCTION_AFTER_CLOSE = date(2026, 12, 7)


def load_calendar(path: Path) -> Calendar:
    raw = read_yaml(path)
    days = {}
    for year, names in dict(raw.get("holidays", {})).items():
        for md, name in dict(names).items():
            try:
                days[date(int(year), *map(int, str(md).split("-")))] = str(name)
            except (TypeError, ValueError):
                raise ConfigError(f"{path.name}: {year}-{md} is not a date") from None
    hours = [{("start" if k == "from" else k): v for k, v in dict(h).items()} for h in raw.get("continuous_trading", [])]
    return Calendar(build(_File, {**raw, "holidays": days, "continuous_trading": hours}, path.name))
