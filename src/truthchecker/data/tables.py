"""All prices of a period as tables: stock x day x five-minute bar.

Prices are those really traded, in rupees. A missing bar is NaN. `fault` is the first bar of a stock's day that cannot be
trusted: from there on the stock is not traded that day, in tests and live alike, and nothing before it changes.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import date

import numpy as np

from truthchecker.core.actions import Actions, Provider
from truthchecker.core.errors import DataError
from truthchecker.core.sessions import BAR_MIN, OPEN_MIN, SLOTS, Calendar
from truthchecker.core.ticks import Ticks
from truthchecker.core.universe import Universe
from truthchecker.data.raw import PRICES, Bools, Floats, Ints, Raw

SLOT_START = np.arange(SLOTS) * BAR_MIN + OPEN_MIN
NO_FAULT = SLOTS
LEAST_MINUTES = 3  # of the five one-minute bars that make a bar
PER_STOCK = (*PRICES, "volume", "fault", "before", "footing", "member", "tick", "step")


@dataclass(frozen=True)
class Late:
    """Price at the start of the second minute of every bar, and the range from there to the end of the bar."""

    open: Floats
    high: Floats
    low: Floats


@dataclass(frozen=True)
class Tables:
    days: tuple[date, ...]
    symbols: tuple[str, ...]
    industry: tuple[str, ...]
    open: Floats  # (stock, day, bar)
    high: Floats
    low: Floats
    close: Floats
    volume: Floats
    fault: Ints  # (stock, day)
    before: Floats  # (stock, day): last price of the session before, on this day's footing; NaN if unknown
    footing: Floats  # (stock, day): ratios between two days put their prices on one footing
    member: Bools  # (stock, day)
    tick: Floats  # (stock, day): the exchange's price step in rupees
    step: Floats  # (stock, day): price step found in the data; coarser than the tick for some old prices
    trading: Bools  # (day, bar): continuous trading, as opposed to the change-over to the closing auction
    late: Late | None = None

    def __post_init__(self) -> None:
        n, d = len(self.symbols), len(self.days)
        for name, shape in (("open", (n, d, SLOTS)), ("fault", (n, d)), ("before", (n, d)), ("footing", (n, d)),
                            ("member", (n, d)), ("tick", (n, d)), ("step", (n, d)), ("trading", (d, SLOTS))):  # fmt: skip
            if getattr(self, name).shape != shape:
                raise DataError(f"table {name} has shape {getattr(self, name).shape}, expected {shape}")
        if list(self.days) != sorted(set(self.days)):
            raise DataError("days must rise")
        arrays = [getattr(self, k) for k in (*PER_STOCK, "trading")]
        for a in arrays + ([self.late.open, self.late.high, self.late.low] if self.late else []):
            a.setflags(write=False)

    @property
    def ordinals(self) -> Ints:
        return np.array([d.toordinal() for d in self.days], dtype=np.int64)

    def stock(self, symbol: str) -> int:
        return self.symbols.index(symbol)

    def span(self, a: int, b: int) -> Tables:
        """Days a to b-1, as views."""
        cut = {k: getattr(self, k)[:, a:b] for k in PER_STOCK}
        late = self.late and Late(self.late.open[:, a:b], self.late.high[:, a:b], self.late.low[:, a:b])
        return replace(self, days=self.days[a:b], trading=self.trading[a:b], late=late, **cut)

    def only(self, symbols: tuple[str, ...]) -> Tables:
        at = [self.stock(s) for s in symbols]
        cut = {k: getattr(self, k)[at] for k in PER_STOCK}
        late = self.late and Late(self.late.open[at], self.late.high[at], self.late.low[at])
        return replace(self, symbols=symbols, industry=tuple(self.industry[i] for i in at), late=late, **cut)


def five_from_one(raw: Raw) -> tuple[Raw, dict[str, Floats]]:
    """Five-minute bars from one-minute bars, and for each the price at its second minute with the range after it. A bar of which
    fewer than three minutes are there is left out, and so counts as missing."""
    if raw.minutes != 1:
        raise DataError("one-minute bars are needed")
    group = (raw.start - OPEN_MIN % BAR_MIN) // BAR_MIN
    _, back, count = np.unique(group, return_inverse=True, return_counts=True)
    enough = count[back] >= LEAST_MINUTES
    raw, group = raw.take(enough), group[enough]
    first = np.flatnonzero(np.r_[True, np.diff(group) > 0]) if len(raw) else np.zeros(0, np.int64)
    last = np.r_[first[1:], len(raw)] - 1 if len(raw) else first
    bars = Raw(
        raw.symbol, BAR_MIN, group[first] * BAR_MIN + OPEN_MIN % BAR_MIN, raw.open[first],
        np.maximum.reduceat(raw.high, first) if len(raw) else raw.high,
        np.minimum.reduceat(raw.low, first) if len(raw) else raw.low,
        raw.close[last], np.add.reduceat(raw.volume, first) if len(raw) else raw.volume,
    )  # fmt: skip
    after = raw.start % BAR_MIN != OPEN_MIN % BAR_MIN  # not the first minute of its bar
    late: dict[str, Floats] = {k: np.full(len(bars), np.nan) for k in ("open", "high", "low")}
    if after.any():
        r = raw.take(after)
        g = (r.start - OPEN_MIN % BAR_MIN) // BAR_MIN
        f = np.flatnonzero(np.r_[True, np.diff(g) > 0])
        at = np.searchsorted(group[first], g[f])
        late["open"][at] = r.open[f]
        late["high"][at] = np.maximum.reduceat(r.high, f)
        late["low"][at] = np.minimum.reduceat(r.low, f)
    return bars, late


def build_tables(
    raws: Mapping[str, Raw],
    calendar: Calendar,
    universe: Universe,
    actions: Actions,
    ticks: Ticks,
    first: date,
    last: date,
    late: Mapping[str, dict[str, Floats]] | None = None,
    live: bool = False,
) -> Tables:
    """`raws` are five-minute bars as downloaded. With `live`, the last day is still running: bars that have not come yet are
    simply missing and are no fault."""
    from truthchecker.data.checks import first_fault  # the rules need this module's constants

    symbols = tuple(raws)
    days = tuple(calendar.full_days(first, last))
    if not days or not symbols:
        raise DataError("no days or no stocks")
    ordinals = np.array([d.toordinal() for d in days], dtype=np.int64)
    n, count = len(symbols), len(days)
    roles = [calendar.minutes(d) for d in days]
    trading = np.array([[r.get(int(m)) == "trade" for m in SLOT_START] for r in roles])
    px = {k: np.full((n, count, SLOTS), np.nan) for k in (*PRICES, "volume")}
    extra = {k: np.full((n, count, SLOTS), np.nan) for k in ("open", "high", "low")} if late is not None else None
    fault, before = np.zeros((n, count), np.int64), np.full((n, count), np.nan)
    footing = np.ones((n, count))
    tick, step = np.full((n, count), np.nan), np.full((n, count), np.nan)
    member = np.array([[universe.has(s, d) for d in days] for s in symbols])
    sessions = [s.day.toordinal() for s in calendar.sessions(days[0], days[-1])]
    previous = dict(zip(sessions[1:], sessions[:-1], strict=True))

    for i, (sym, raw) in enumerate(raws.items()):
        if raw.minutes != BAR_MIN:
            raise DataError(f"{sym}: five-minute bars are needed")
        day, slot = raw.day, (raw.minute - OPEN_MIN) // BAR_MIN
        at = np.searchsorted(ordinals, day)
        ok = (at < count) & (raw.minute >= OPEN_MIN) & (slot < SLOTS) & ((raw.minute - OPEN_MIN) % BAR_MIN == 0)
        ok[ok] &= ordinals[at[ok]] == day[ok]
        as_given = {k: np.full((count, SLOTS), np.nan) for k in (*PRICES, "volume")}
        for k in as_given:
            as_given[k][at[ok], slot[ok]] = raw.column(k)[ok]
        fault[i] = first_fault(as_given, trading, running_last=live)
        stacked = np.stack([as_given[k] for k in PRICES], axis=1)
        traded, volume = actions.as_traded(sym, ordinals, stacked, as_given["volume"])
        final = _last_prices(raw, actions, sym)
        lasts = np.array([final.get(int(o), np.nan) for o in ordinals])
        tick[i] = _exchange_ticks(days, lasts, ticks)
        changed = ordinals < max((a.date.toordinal() for a in actions.of(sym) if a.provider != Provider()), default=0)
        grid = tick[i][:, None, None]
        near = np.round(np.round(traded / grid) * grid * 100) / 100
        slip = np.abs(near - traded) < 0.0101  # the provider sometimes cuts off the last digit, 1197.60 becomes 1197.59
        exact = np.round(traded * 100) / 100
        traded = np.where(changed[:, None, None] | slip, near, exact)  # what the provider changed is rounded back to the tick
        for j, k in enumerate(PRICES):
            px[k][i] = traded[:, j]
        px["volume"][i] = np.round(volume)
        step[i] = _data_step(traded, _changes(actions, sym), ordinals)
        footing[i] = actions.footing(sym, ordinals, lasts)
        before[i] = _before(ordinals, previous, final, actions, sym)
        if extra is not None and late is not None and sym in late:
            for k in extra:
                values = np.full((count, SLOTS), np.nan)
                values[at[ok], slot[ok]] = late[sym][k][ok]
                extra[k][i] = np.round(actions.as_traded(sym, ordinals, values[:, None], as_given["volume"])[0][:, 0] * 100) / 100
    return Tables(
        days, symbols, tuple(universe.industry(s) for s in symbols), px["open"], px["high"], px["low"], px["close"],
        px["volume"], fault, before, footing, member, tick, step, trading, Late(**extra) if extra is not None else None,
    )  # fmt: skip


def _exchange_ticks(days: tuple[date, ...], lasts: Floats, ticks: Ticks) -> Floats:
    """The step in force each day, set by the last price of the month before (in the first month by the first known price)."""
    out = np.full(len(days), np.nan)
    known = lasts[np.isfinite(lasts)]
    ruling = float(known[0]) if len(known) else np.nan
    for j, d in enumerate(days):
        if j and days[j - 1].month != d.month:
            month = lasts[:j][np.isfinite(lasts[:j])]
            ruling = float(month[-1]) if len(month) else ruling
        out[j] = float(ticks.of(d, ruling)) if np.isfinite(ruling) else np.nan
    return out


def _changes(actions: Actions, symbol: str) -> list[int]:
    """Days on which the provider's treatment of prices changes."""
    return sorted(a.date.toordinal() for a in actions.of(symbol) if a.provider.scale != 1 or a.provider.minus)


def _data_step(traded: Floats, changes: list[int], ordinals: Ints) -> Floats:
    """Largest step that all earlier prices of a stretch are multiples of. A stretch ends where the provider's treatment of prices
    changes, which makes older prices coarser. Unknown on the first day of a stretch."""
    out = np.full(len(ordinals), np.nan)
    edges = [0, *np.searchsorted(ordinals, changes).tolist(), len(ordinals)]
    per_day = np.array(
        [int(np.gcd.reduce(np.round(p[np.isfinite(p)] * 100).astype(np.int64), initial=0)) for p in traded], np.int64
    )
    for a, b in itertools.pairwise(edges):
        if b - a > 1:
            so_far = np.gcd.accumulate(per_day[a : b - 1])
            out[a + 1 : b] = np.where(so_far > 0, so_far / 100, np.nan)
    return out


def _last_prices(raw: Raw, actions: Actions, symbol: str) -> dict[int, float]:
    """Last traded price of every session in the file, evening sessions and closing auctions included."""
    has = raw.volume > 0
    day, close = raw.day[has], raw.close[has]
    if not len(day):
        return {}
    last = np.r_[np.flatnonzero(np.diff(day)), len(day) - 1]
    traded, _ = actions.as_traded(symbol, day[last], close[last][:, None], np.ones((len(last), 1)))
    return dict(zip(day[last].tolist(), (np.round(traded[:, 0] * 100) / 100).tolist(), strict=True))


def _before(ordinals: Ints, previous: dict[int, int], final: dict[int, float], actions: Actions, symbol: str) -> Floats:
    out = np.full(len(ordinals), np.nan)
    for j, o in enumerate(ordinals.tolist()):
        p = previous.get(o)
        if p is None or p not in final:
            continue
        price = final[p]
        for a in actions.of(symbol):
            if p < a.date.toordinal() <= o:
                price *= a.footing(final[p])
        out[j] = price
    return out


@dataclass(frozen=True)
class Problem:
    """Something the data checks found."""

    rule: str
    level: str  # "block" keeps the stock out, "stop" ends its day at a bar, "warn" only tells
    symbol: str
    what: str
    count: int = 1
    days: tuple[date, ...] = field(default=())
