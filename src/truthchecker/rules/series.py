"""Every series a strategy may use. The value at a bar is made from that bar and what came before it, never from later ones.

Bars from the first fault of a day on are unknown. Windows over earlier days need 80% of their sessions, and none
reaches back over a long gap. Prices of earlier days
are put on the footing of the day that looks at them, so a split in between does not show.
"""

from __future__ import annotations

import math
import warnings
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import numpy as np

from truthchecker.core.sessions import SLOTS
from truthchecker.data.raw import Bools, Floats
from truthchecker.data.tables import SLOT_START, Tables
from truthchecker.rules.language import CONDITION, COUNT, FIELD, NUMBER, UNKNOWN, YES, Array, Function
from truthchecker.trading.fills import good_bars

SERIES_VERSION = 1
KEEP = 12  # results kept for the next variant of a search
ENOUGH = 0.8  # part of a window's sessions that must be known
PRICE_FIELDS = frozenset({"open", "high", "low", "close"})

FIELDS: dict[str, str] = {
    "open": "first price of the bar",
    "high": "highest price of the bar",
    "low": "lowest price of the bar",
    "close": "last price of the bar",
    "turnover": "rupees traded in the bar",
    "bar": "number of the bar: 0 for 09:15 to 09:20",
    "minute": "start of the bar in minutes since midnight",
    "day_open": "first price of the day",
    "day_high": "highest price of the day so far",
    "day_low": "lowest price of the day so far",
    "day_turnover": "rupees traded today so far",
    "vwap": "average price of the day so far, weighted by shares traded",
    "before": "last price of the session before",
    "prev_high": "highest price of the session before",
    "prev_low": "lowest price of the session before",
    "market_move": "average move of all index stocks since the open, in percent",
    "market_up": "percent of index stocks above their first price of the day",
    "industry_move": "average move of the other stocks of the industry since the open, in percent",
}


def _per_bar(n: int) -> int:
    """Sessions needed for a window of n bars that runs through earlier days."""
    return -(-n // SLOTS) + 1


FUNCTIONS: dict[str, Function] = {
    "abs": Function((NUMBER,), NUMBER, "size without the sign"),
    "min": Function((NUMBER, NUMBER), NUMBER, "the smaller of two"),
    "max": Function((NUMBER, NUMBER), NUMBER, "the larger of two"),
    "prev": Function((NUMBER, COUNT), NUMBER, "value n bars ago, today"),
    "average": Function((NUMBER, COUNT), NUMBER, "average of the last n bars of today"),
    "stdev": Function((NUMBER, COUNT), NUMBER, "spread (standard deviation) over the last n bars of today"),
    "ema": Function((NUMBER, COUNT), NUMBER, "exponential average over today's bars, known after n of them"),
    "highest": Function((NUMBER, COUNT), NUMBER, "highest value of the last n bars of today, this one included"),
    "lowest": Function((NUMBER, COUNT), NUMBER, "lowest value of the last n bars of today, this one included"),
    "crosses_above": Function((NUMBER, NUMBER), CONDITION, "the first is above the second and was not one bar ago"),
    "crosses_below": Function((NUMBER, NUMBER), CONDITION, "the first is below the second and was not one bar ago"),
    "count": Function((CONDITION, COUNT), NUMBER, "in how many of the last n bars of today a condition held"),
    "bars_since_first": Function((CONDITION,), NUMBER, "bars since a condition first held today"),
    "at_first": Function((NUMBER, CONDITION), NUMBER, "value at the bar in which a condition first held today"),
    "highest_since_first": Function((NUMBER, CONDITION), NUMBER, "highest value since a condition first held today"),
    "lowest_since_first": Function((NUMBER, CONDITION), NUMBER, "lowest value since a condition first held today"),
    "opening_high": Function((COUNT,), NUMBER, "highest price of the first n bars, known when they are over"),
    "opening_low": Function((COUNT,), NUMBER, "lowest price of the first n bars, known when they are over"),
    "long_average": Function((FIELD, COUNT), NUMBER, "average of the last n bars, reaching into earlier days", _per_bar),
    "long_ema": Function(
        (FIELD, COUNT), NUMBER, "exponential average that runs through all days, known after 3n bars", lambda n: _per_bar(3 * n)
    ),
    "long_stdev": Function((FIELD, COUNT), NUMBER, "spread of the last n bars, reaching into earlier days", _per_bar),
    "long_highest": Function((FIELD, COUNT), NUMBER, "highest of the last n bars, reaching into earlier days", _per_bar),
    "long_lowest": Function((FIELD, COUNT), NUMBER, "lowest of the last n bars, reaching into earlier days", _per_bar),
    "rsi": Function((COUNT,), NUMBER, "relative strength index of n bars, reaching into earlier days", lambda n: _per_bar(3 * n)),
    "true_range": Function(
        (COUNT,), NUMBER, "average true range of the last n bars in rupees, reaching into earlier days", _per_bar
    ),
    "usual_range": Function(
        (COUNT,), NUMBER, "average of high minus low over the last n sessions, in percent of the price", lambda n: n
    ),
    "usual_turnover": Function(
        (COUNT,), NUMBER, "usual rupees traded in this bar's time of day, middle of the last n sessions", lambda n: n
    ),
    "usual_day_turnover": Function(
        (COUNT,), NUMBER, "usual rupees traded up to this bar, average of the last n sessions", lambda n: n
    ),
    "day_average": Function((COUNT,), NUMBER, "average last price of the n sessions before today", lambda n: n),
    "day_highest": Function((COUNT,), NUMBER, "highest price of the n sessions before today", lambda n: n),
    "day_lowest": Function((COUNT,), NUMBER, "lowest price of the n sessions before today", lambda n: n),
}


class TableSeries:
    """Works out series for all stocks of a set of tables at once and keeps the plain fields."""

    def __init__(self, t: Tables, in_time: Bools | None = None):
        """`in_time`: (stock, bar) of the last day, while it is followed. A share whose price came too late stays out of the averages
        over all shares at that bar for ever, because the decisions of that bar were made without it."""
        self.t, self._in_time = t, in_time
        self.good = good_bars(t) & np.isfinite(t.close)
        self._kept: dict[str, Array] = {}
        self._calls: OrderedDict[tuple[Any, ...], Array] = OrderedDict()  # the last few results that need no other series

    # --- fields ----------------------------------------------------------------------------------

    def value(self, name: str) -> Array:
        if name not in self._kept:
            if name not in FIELDS:
                raise KeyError(name)
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore", RuntimeWarning)  # days without prices
                x = np.broadcast_to(self._field(name), self.good.shape)
            x.setflags(write=False)
            self._kept[name] = x
        return self._kept[name]

    def _known(self, x: Floats) -> Floats:
        return np.where(self.good, x, np.nan)

    def _field(self, name: str) -> Array:
        t, v = self.t, self.value
        match name:
            case "open" | "high" | "low" | "close":
                return self._known(getattr(t, name))
            case "turnover":
                return self._known((t.high + t.low + t.close) / 3 * t.volume)
            case "bar":
                return np.arange(SLOTS, dtype=float)
            case "minute":
                return SLOT_START.astype(float)
            case "day_open":
                return self._known(np.broadcast_to(v("open")[:, :, :1], self.good.shape))
            case "day_high":
                return np.maximum.accumulate(v("high"), axis=2)
            case "day_low":
                return np.minimum.accumulate(v("low"), axis=2)
            case "day_turnover":
                return np.cumsum(v("turnover"), axis=2)
            case "vwap":
                return v("day_turnover") / np.cumsum(self._known(t.volume), axis=2)
            case "before":
                return t.before[:, :, None]
            case "prev_high" | "prev_low":
                day = np.where(
                    t.fault >= SLOTS, (np.nanmax if name == "prev_high" else np.nanmin)(getattr(t, name[5:]), axis=2), np.nan
                )
                ratio = t.footing[:, :-1] / t.footing[:, 1:]
                near = np.array([(b - a).days <= 7 for a, b in zip(t.days, t.days[1:], strict=False)])
                out = np.full(t.fault.shape, np.nan)
                out[:, 1:] = np.where(near, exact(day[:, :-1] * ratio), np.nan)
                return out[:, :, None]
            case "market_move":
                return np.nanmean(self._moves(), axis=0, keepdims=True) * 100
            case "market_up":
                m = self._moves()
                return np.nansum(m > 0, axis=0, keepdims=True) / np.isfinite(m).sum(axis=0, keepdims=True) * 100
            case _:  # industry_move
                m = self._moves()
                out = np.full(self.good.shape, np.nan)
                kinds = np.array(t.industry)
                for kind in set(t.industry):
                    at = np.flatnonzero(kinds == kind)
                    part = m[at]
                    known = np.isfinite(part)
                    total, n = np.where(known, part, 0).sum(axis=0), known.sum(axis=0)
                    out[at] = (total - np.where(known, part, 0)) / (n - known) * 100
                return np.where(np.isfinite(out), out, v("market_move"))

    def _moves(self) -> Floats:
        """Move since the open of index members."""
        if "moves" not in self._kept:
            x = self.value("close") / self.value("day_open") - 1
            x = np.where(self.t.member[:, :, None], x, np.nan)
            if self._in_time is not None:
                x[:, -1] = np.where(self._in_time, x[:, -1], np.nan)
            self._kept["moves"] = x
        return self._kept["moves"]

    # --- functions -------------------------------------------------------------------------------

    def call(self, name: str, args: list[Any]) -> Array:
        key = (name, *args) if all(isinstance(a, (int, str)) for a in args) else None
        if key is not None and key in self._calls:
            self._calls.move_to_end(key)
            return self._calls[key]
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore", RuntimeWarning)
            f: Callable[..., Array] = getattr(self, f"_{name}")
            out = f(*args)
        if key is not None:
            out.setflags(write=False)
            self._calls[key] = out
            if len(self._calls) > KEEP:
                self._calls.popitem(last=False)
        return out

    def _full(self, x: Array) -> Array:
        return np.broadcast_to(x, self.good.shape)

    def _abs(self, x: Array) -> Array:
        return np.abs(x)

    def _min(self, x: Array, y: Array) -> Array:
        return np.minimum(x, y)

    def _max(self, x: Array, y: Array) -> Array:
        return np.maximum(x, y)

    def _prev(self, x: Array, n: int) -> Array:
        x = self._full(x)
        out = np.full(x.shape, np.nan)
        if n < SLOTS:
            out[:, :, n:] = x[:, :, :-n]
        return out

    def _window(self, x: Array, n: int, f: Callable[..., Array]) -> Array:
        x = self._full(x)
        out = np.full(x.shape, np.nan)
        if n <= SLOTS:
            out[:, :, n - 1 :] = f(np.lib.stride_tricks.sliding_window_view(x, n, axis=2), axis=3)
        return out

    def _average(self, x: Array, n: int) -> Array:
        return self._window(x, n, np.mean)

    def _stdev(self, x: Array, n: int) -> Array:
        return self._window(x, n, np.std)

    def _highest(self, x: Array, n: int) -> Array:
        return self._window(x, n, np.max)

    def _lowest(self, x: Array, n: int) -> Array:
        return self._window(x, n, np.min)

    def _ema(self, x: Array, n: int) -> Array:
        x = self._full(x)
        a, out = 2 / (n + 1), np.full(x.shape, np.nan)
        e = x[:, :, 0]
        for k in range(SLOTS):
            e = x[:, :, k] if k == 0 else e + a * (x[:, :, k] - e)
            if k >= n - 1:
                out[:, :, k] = e
        return out

    def _crosses_above(self, x: Array, y: Array) -> Array:
        x, y = self._full(x), self._full(y)
        px, py = self._prev(x, 1), self._prev(y, 1)
        known = np.isfinite(x) & np.isfinite(y) & np.isfinite(px) & np.isfinite(py)
        return np.where(known, (x > y) & (px <= py), UNKNOWN).astype(np.int8)

    def _crosses_below(self, x: Array, y: Array) -> Array:
        return self._crosses_above(-self._full(x), -self._full(y))

    def _count(self, c: Array, n: int) -> Array:
        c = self._full(c)
        return self._window(np.where(c == UNKNOWN, np.nan, c == YES).astype(float), n, np.sum)

    def _first(self, c: Array) -> tuple[Bools, Array]:
        """Whether a condition has held yet today, and the bar in which it first did."""
        c = self._full(c) == YES
        return np.logical_or.accumulate(c, axis=2), np.argmax(c, axis=2)

    def _bars_since_first(self, c: Array) -> Array:
        seen, k = self._first(c)
        return np.where(seen, np.arange(SLOTS) - k[:, :, None], np.nan)

    def _at_first(self, x: Array, c: Array) -> Array:
        seen, k = self._first(c)
        return np.where(seen, np.take_along_axis(self._full(x), k[:, :, None], axis=2), np.nan)

    def _highest_since_first(self, x: Array, c: Array) -> Array:
        seen, _ = self._first(c)
        out = np.maximum.accumulate(np.where(seen, self._full(x), -np.inf), axis=2)
        return np.where(seen, out, np.nan)

    def _lowest_since_first(self, x: Array, c: Array) -> Array:
        return -self._highest_since_first(-self._full(x), c)

    def _opening(self, name: str, n: int, f: Callable[..., Array]) -> Array:
        out = np.full(self.good.shape, np.nan)
        if n <= SLOTS:
            out[:, :, n - 1 :] = f(self.value(name)[:, :, :n], axis=2, keepdims=True)
        return self._known(out)

    def _opening_high(self, n: int) -> Array:
        return self._opening("high", n, np.max)

    def _opening_low(self, n: int) -> Array:
        return self._opening("low", n, np.min)

    # Windows that reach into earlier days work on one long line of the bars that are known.

    def _line(self, name: str) -> tuple[Floats, Floats]:
        """Prices on one common footing, and the footing of each day."""
        foot = self.t.footing[:, :, None]
        return np.asarray(self.value(name) * foot), foot

    def _along(self, reach: int, f: Callable[..., Floats], *series: Floats) -> Floats:
        """Apply `f` to the known bars of each stock in the order of time, and put the results back in their places. A value that
        needs `reach` bars is unknown if they go back further than so many bars usually do, as after a long gap."""
        known = self.good
        out = np.full(known.shape, np.nan)
        session = np.repeat(np.arange(known.shape[1]), SLOTS)
        most = math.ceil(reach / SLOTS / ENOUGH) + 1
        for i in range(len(known)):
            at = np.flatnonzero(known[i])
            if len(at) < reach:
                continue
            values = f(*(x[i].reshape(-1)[at] for x in series))
            first = session[at[: len(at) - reach + 1]]
            values[: reach - 1] = np.nan
            values[reach - 1 :][session[at[reach - 1 :]] - first > most] = np.nan
            line = np.full(known[i].size, np.nan)
            line[at] = values
            out[i] = line.reshape(known[i].shape)
        return out

    def _long(self, name: str, n: int, f: Callable[..., Array]) -> Array:
        x, foot = self._line(name)

        def one(line: Floats) -> Floats:
            return np.concatenate([np.full(n - 1, np.nan), f(np.lib.stride_tricks.sliding_window_view(line, n), axis=1)])

        return exact(self._along(n, one, x) / foot)

    def _long_average(self, name: str, n: int) -> Array:
        return self._long(name, n, np.mean)

    def _long_stdev(self, name: str, n: int) -> Array:
        return self._long(name, n, np.std)

    def _long_highest(self, name: str, n: int) -> Array:
        return self._long(name, n, np.max)

    def _long_lowest(self, name: str, n: int) -> Array:
        return self._long(name, n, np.min)

    def _long_ema(self, name: str, n: int) -> Array:
        x, foot = self._line(name)
        return exact(self._along(3 * n, lambda line: smoothed(line, 2 / (n + 1), 1), x) / foot)

    def _rsi(self, n: int) -> Array:
        x, _ = self._line("close")

        def one(line: Floats) -> Floats:
            step = np.diff(line, prepend=line[0])
            up, down = smoothed(np.maximum(step, 0), 1 / n, 1), smoothed(np.maximum(-step, 0), 1 / n, 1)
            return np.where(up + down > 0, 100 * up / (up + down), 50)

        return exact(self._along(3 * n, one, x))

    def _true_range(self, n: int) -> Array:
        high, foot = self._line("high")

        def one(h: Floats, lo: Floats, c: Floats) -> Floats:
            last = np.r_[c[0], c[:-1]]
            size = np.maximum(h, last) - np.minimum(lo, last)
            return np.concatenate([np.full(n - 1, np.nan), np.lib.stride_tricks.sliding_window_view(size, n).mean(axis=1)])

        return exact(self._along(n, one, high, self._line("low")[0], self._line("close")[0]) / foot)

    # Windows over sessions use whole sessions only.

    def _whole(self, x: Floats) -> Floats:
        return np.where(self.t.fault >= SLOTS, x, np.nan)

    def _over_days(self, x: Floats, n: int, f: Callable[..., Array]) -> Floats:
        """`f` over the n sessions before each day along the second axis; unknown sessions are left out if at most a fifth."""
        out = np.full(x.shape, np.nan)
        d = x.shape[1]
        if n < d:
            w = np.lib.stride_tricks.sliding_window_view(x, n, axis=1)[:, : d - n]
            enough = np.isfinite(w).sum(axis=-1) >= max(1, int(np.ceil(ENOUGH * n)))
            out[:, n:] = np.where(enough, f(w, axis=-1), np.nan)
        return out

    def _usual_range(self, n: int) -> Array:
        t = self.t
        size = (np.nanmax(t.high, axis=2) - np.nanmin(t.low, axis=2)) / t.close[:, :, -1] * 100
        return self._over_days(self._whole(size), n, np.nanmean)[:, :, None]

    def _usual_turnover(self, n: int) -> Array:
        x = np.where((self.t.fault >= SLOTS)[:, :, None], self.value("turnover"), np.nan)
        return self._over_days(x, n, _middle)

    def _usual_day_turnover(self, n: int) -> Array:
        x = np.where((self.t.fault >= SLOTS)[:, :, None], self.value("day_turnover"), np.nan)
        return self._over_days(x, n, np.nanmean)

    def _days(self, x: Floats, n: int, f: Callable[..., Array]) -> Array:
        """A price per session, seen from the footing of each day."""
        return exact(self._over_days(self._whole(x) * self.t.footing, n, f) / self.t.footing)[:, :, None]

    def _day_average(self, n: int) -> Array:
        return self._days(self.t.close[:, :, -1], n, np.nanmean)

    def _day_highest(self, n: int) -> Array:
        return self._days(np.nanmax(self.t.high, axis=2), n, np.nanmax)

    def _day_lowest(self, n: int) -> Array:
        return self._days(np.nanmin(self.t.low, axis=2), n, np.nanmin)


def exact(x: Array) -> Array:
    """Prices that were moved to another footing and back differ from the original in the last digit. Rounded to a millionth of a rupee
    they are equal again, so that comparisons with a bar's own price are right and later events cannot change them."""
    return np.asarray(np.round(x, 6))


def _middle(w: Array, axis: int) -> Array:
    """Median of the known values. Unknown ones are sorted to the end."""
    w = np.sort(w, axis=axis)
    n = np.isfinite(w).sum(axis=axis, keepdims=True)
    a, b = (np.take_along_axis(w, np.maximum(k, 0), axis=axis) for k in ((n - 1) // 2, n // 2))
    return np.where(n > 0, (a + b) / 2, np.nan).squeeze(axis)


def smoothed(x: Floats, a: float, least: int) -> Floats:
    """Exponential smoothing: s = s + a (x - s), starting with the first value, unknown for the first `least` - 1 values."""
    n = len(x)
    if a >= 1:  # nothing of the past is kept
        return np.concatenate([np.full(min(least - 1, n), np.nan), x[least - 1 :]])
    out = np.empty(n)
    keep = 1 - a
    block = max(int(30 / a), 64)  # powers of `keep` stay far from underflow within a block
    powers = keep ** np.arange(block + 1)
    s = float(x[0]) if n else 0.0
    for start in range(0, n, block):
        part = x[start : start + block]
        k = len(part)
        inner = np.cumsum(part / powers[1 : k + 1]) * a  # s_k = keep^k (s_0 + a sum x_j / keep^j)
        out[start : start + k] = powers[1 : k + 1] * (s + inner)
        s = float(out[start + k - 1])
    out[: min(least - 1, n)] = np.nan
    return out


__all__ = ["FIELDS", "FUNCTIONS", "PRICE_FIELDS", "SERIES_VERSION", "TableSeries", "smoothed"]
