"""Does a rule look into the future? Every experiment is asked, whatever the strategy language promises.

All prices after a random moment are removed and the signals are worked out again. Everything decided up to that moment must be the
same as before. A strategy or a series that uses a later price changes and is caught.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np

from truthchecker.core.errors import InvalidRun
from truthchecker.core.sessions import SLOTS
from truthchecker.data.tables import NO_FAULT, Late, Tables
from truthchecker.trading.engine import Signals

FIELDS = ("stock", "day", "bar", "side", "price", "stop", "target", "hold", "rank")


def cut_after(t: Tables, day: int, bar: int) -> Tables:
    """The tables as they were when this bar had just finished."""
    s = t.span(0, day + 1)
    cols = {}
    for k in ("open", "high", "low", "close", "volume"):
        x = getattr(s, k).copy()
        x[:, day, bar + 1 :] = np.nan
        cols[k] = x
    late = None
    if s.late:
        parts = [getattr(s.late, k).copy() for k in ("open", "high", "low")]
        for x in parts:
            x[:, day, bar + 1 :] = np.nan
        late = Late(*parts)
    fault = s.fault.copy()
    fault[:, day] = np.where(fault[:, day] <= bar, fault[:, day], NO_FAULT)
    return replace(s, **cols, late=late, fault=fault)


def check_no_look_ahead(signals: Callable[[Tables], Signals], t: Tables, first: int, seed: int, times: int = 3) -> int:
    """Raises InvalidRun if a decision changes when later prices are taken away. Returns the number of decisions compared."""
    whole = signals(t)
    if not len(whole):
        return 0
    rng = np.random.default_rng(seed)
    days = np.unique(whole.day[whole.day >= first])
    compared = 0
    for day in rng.choice(days, min(times, len(days)), replace=False).tolist():
        bars = whole.bar[whole.day == day]  # a moment at which something was decided, so that the check has something to see
        bar = min(int(rng.choice(bars)), SLOTS - 2)
        now = signals(cut_after(t, int(day), bar))
        known = np.flatnonzero((whole.day < day) | ((whole.day == day) & (whole.bar <= bar)))
        same = len(now) == len(known) and all(
            np.array_equal(getattr(now, k), getattr(whole, k)[known], equal_nan=True) for k in FIELDS
        )
        if not same:
            raise InvalidRun(
                f"signals change when the prices after {t.days[int(day)]} are taken away: something looks into the future"
            )
        compared += len(now)
    return compared


__all__ = ["check_no_look_ahead", "cut_after"]
