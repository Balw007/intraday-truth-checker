"""The prices of the running day exactly as they were first seen.

Decisions are made on what is known at the moment. If the price service corrects a bar later, the decision was still made on the old
one. So every finished minute is kept as it came first, also over a restart, and the correction only shows in the next day's check.
"""

from __future__ import annotations

import io
from datetime import date
from pathlib import Path

import numpy as np

from truthchecker.core.errors import DataError
from truthchecker.core.sessions import BAR_MIN, OPEN_MIN, SLOTS
from truthchecker.data.raw import EPOCH, PRICES, Ints, Raw
from truthchecker.records.files import read_bytes, write_whole

MINUTES = SLOTS * BAR_MIN
COLS = (*PRICES, "volume")


class Seen:
    def __init__(self, folder: Path, day: date, symbols: tuple[str, ...]):
        self.day, self.symbols = day, symbols
        self.path = folder / f"{day.isoformat()}_first_seen.npz"
        self.values = {k: np.full((len(symbols), MINUTES), np.nan) for k in COLS}
        self.newest = np.full(len(symbols), -1)  # last finished minute of each stock
        self._end: dict[int, tuple[float, ...]] = {}  # the newest minute of the last answer after its end
        if self.path.exists():
            self._load()

    def _load(self) -> None:
        try:
            with np.load(io.BytesIO(read_bytes(self.path)), allow_pickle=False) as z:
                old = {k: z[k] for k in z.files}
            names = [str(s) for s in old["symbols"]]
            for i, s in enumerate(self.symbols):
                if s in names:
                    for k in COLS:
                        self.values[k][i] = old[k][names.index(s)]
                    self.newest[i] = old["newest"][names.index(s)]
        except (ValueError, OSError, KeyError, EOFError) as exc:
            raise DataError(
                f"{self.path.name} is damaged ({type(exc).__name__}); delete it to go on without the prices seen before"
            ) from None

    def add(self, symbol: str, raw: Raw, running: int = MINUTES) -> None:
        """New minutes of one stock. A minute is finished when a later one exists. The newest one is finished when it is over by the
        clock and two answers in a row tell the same about it: the service leaves the running minute out, so nothing later comes
        until a whole minute has passed. A price from later than the `running` minute cannot be true and is left out."""
        if raw.minutes != 1:
            raise DataError("one-minute bars are needed")
        i = self.symbols.index(symbol)
        minute = raw.start - (self.day.toordinal() - EPOCH) * 1440 - OPEN_MIN
        minute = np.where(minute <= running, minute, -1)
        inside = (minute >= 0) & (minute < MINUTES)
        if not inside.any():
            return
        k = int(np.argmax(minute))
        last = int(minute[k])
        end = (float(last), *(float(raw.column(c)[k]) for c in COLS))
        done = last  # minutes before this one are finished
        if last < running:  # it is over, and what was told while it ran does not count
            done += self._end.get(i) == end
            self._end[i] = end
        new = inside & (minute < done) & (minute > self.newest[i])
        for c in COLS:
            self.values[c][i, minute[new]] = raw.column(c)[new]
        self.newest[i] = max(int(self.newest[i]), min(done - 1, MINUTES - 1))

    def finish(self) -> None:
        """After the close every minute that came is final."""
        for i in range(len(self.symbols)):
            self.newest[i] = MINUTES - 1

    def complete(self) -> Ints:
        """Number of finished five-minute bars of each stock."""
        return np.asarray((self.newest + 1) // BAR_MIN, dtype=np.int64)

    def raw(self, symbol: str, bars: int | None = None) -> Raw:
        """The minutes of one stock in its finished five-minute bars, at most `bars` of them. Half a bar is no bar."""
        i = self.symbols.index(symbol)
        finished = int(self.complete()[i])
        there = np.isfinite(self.values["close"][i])
        there &= np.arange(MINUTES) < (finished if bars is None else min(bars, finished)) * BAR_MIN
        at = np.flatnonzero(there)
        start = (self.day.toordinal() - EPOCH) * 1440 + OPEN_MIN + at
        return Raw(symbol, 1, start.astype(np.int64), *(self.values[k][i, at] for k in COLS))

    def save(self) -> None:
        out = io.BytesIO()
        np.savez_compressed(out, allow_pickle=False, symbols=np.array(self.symbols), newest=self.newest, **self.values)
        write_whole(self.path, out.getvalue())


__all__ = ["MINUTES", "Seen"]
