"""What price an order really gets, measured from each stock's own prices of the sessions before.

Four prices are kept apart: the signal price (close of the signal bar), the expected price (first price when the order can be
there), the simulated fill (with the cost worked out here) and, in forward tests, the price really seen.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

import numpy as np

from truthchecker.core.errors import ConfigError
from truthchecker.core.sessions import SLOTS, minute_of
from truthchecker.core.settings import build, clock, read_yaml
from truthchecker.data.raw import Bools, Floats, Ints
from truthchecker.data.tables import SLOT_START, Tables

LAST_MEASURED = 69  # bars that start before 15:00


@dataclass(frozen=True)
class FillSettings:
    schema: int
    fixed_on: date
    window_sessions: int
    least_sessions: int
    time_curve: dict[str, float]
    wild_constant: float
    wild_slope: float
    wild_cap: float
    floor_ticks: float
    market_factor: float
    stop_factor: float
    stop_share_to_extreme: float
    impact: float
    delay_seconds: float
    delay_share: float
    target_through_bps: float
    most_of_bar: float
    band: float
    lone_times: float
    lone_least_pct: float

    def __post_init__(self) -> None:
        starts = [clock(k) for k in self.time_curve]
        if self.schema != 1 or starts != sorted(starts) or starts[0] != SLOT_START[0]:
            raise ConfigError("the time curve must start at 09:15 and rise")
        if not 2 <= self.least_sessions <= self.window_sessions:
            raise ConfigError("least_sessions must be between 2 and window_sessions")

    @property
    def group(self) -> Ints:
        """Time-of-day group of each bar."""
        starts = np.array([clock(k) for k in self.time_curve])
        return np.asarray(np.searchsorted(starts, SLOT_START, side="right") - 1, dtype=np.int64)


def load_fills(path: Path) -> FillSettings:
    return build(FillSettings, read_yaml(path), path.name)


@dataclass(frozen=True)
class Costs:
    """Costs as parts of the price for an order that fills in a bar: (stock, day, bar). NaN means unknown, and no trade."""

    enter: Floats  # market order after a signal, for the bar's first price or, if known, the price a minute later
    leave: Floats  # exit at the open whose time was known beforehand
    stop: Floats  # resting stop
    room: Floats  # largest order in rupees
    half_spread: Floats  # (stock, day)
    lone: Ints  # 1 if the bar's high is a lone print far from all others, 2 if its low is, 3 if both
    measured_delay: bool  # True if the price a minute later is known, so that the delay is no assumption
    stop_share_to_extreme: float
    target_through: float
    band: float

    def __post_init__(self) -> None:
        for a in (self.enter, self.leave, self.stop, self.room, self.half_spread, self.lone):
            a.setflags(write=False)

    def times(self, k: float) -> Costs:
        """Everything k times as expensive."""
        return replace(self, enter=self.enter * k, leave=self.leave * k, stop=self.stop * k,
                       stop_share_to_extreme=min(self.stop_share_to_extreme * k, 1.0))  # fmt: skip

    def span(self, a: int, b: int) -> Costs:
        return replace(self, enter=self.enter[:, a:b], leave=self.leave[:, a:b], stop=self.stop[:, a:b], room=self.room[:, a:b],
                       half_spread=self.half_spread[:, a:b], lone=self.lone[:, a:b])  # fmt: skip


def trailing_mean(x: Floats, window: int, least: int) -> Floats:
    """Mean over the `window` days before each day, along the second axis, leaving unknown days out. NaN with fewer than `least`."""
    known = np.isfinite(x)
    total = np.cumsum(np.where(known, x, 0.0), axis=1)
    count = np.cumsum(known, axis=1)
    d = x.shape[1]
    before = np.arange(d) - 1
    far = before - window
    pad = [(0, 0), (1, 0)] + [(0, 0)] * (x.ndim - 2)
    total, count = np.pad(total, pad), np.pad(count, pad)  # entry k holds the first k days
    a, b = np.maximum(far + 1, 0), before + 1
    n = count[:, b] - count[:, a]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n >= least, (total[:, b] - total[:, a]) / n, np.nan)


def good_bars(t: Tables) -> Bools:
    """Bars before the first fault of their day."""
    return np.asarray(np.arange(SLOTS) < t.fault[:, :, None])


def measure(t: Tables, s: FillSettings, order_value: float, favourable: bool = False) -> Costs:
    """`favourable`: the least an order can cost: half the spread, no delay, no safety margin. Only used to be fair when a rule
    is rejected."""
    good = good_bars(t)
    group = s.group
    groups = int(group.max()) + 1
    curve = np.array(list(s.time_curve.values()))[group]
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # days without prices
        jump = np.full_like(t.open, np.nan)
        jump[:, :, 1:] = np.where(good[:, :, 1:], np.abs(t.open[:, :, 1:] / t.close[:, :, :-1] - 1), np.nan)
        base = trailing_mean(np.nanmean(jump[:, :, 1:LAST_MEASURED], axis=2), s.window_sessions, s.least_sessions)
        width = np.where(good, t.high / t.low - 1, np.nan)
        move2 = np.where(good, (t.close / t.open - 1) ** 2, np.nan)
        rupees = np.where(good, t.close * t.volume, np.nan)
        fills = np.arange(SLOTS) > 0  # no order can fill in the first bar, and it moves more than any other
        by_group = [(group == g) & fills for g in range(groups)]

        def usual(x: Floats, middle: bool) -> Floats:
            daily = np.stack([(np.nanmedian if middle else np.nanmean)(x[:, :, k], axis=2) for k in by_group], axis=2)
            return trailing_mean(daily, s.window_sessions, s.least_sessions)[:, :, group]

        usual_width, usual_move = usual(width, True), np.sqrt(usual(move2, False))
        usual_rupees = usual(rupees, True)
        whole = t.fault >= SLOTS  # a day without prices is unknown, not quiet
        day_rupees = trailing_mean(np.where(whole, np.nansum(rupees, axis=2), np.nan), s.window_sessions, s.least_sessions)
        day_move = np.sqrt(trailing_mean(np.where(whole, np.nansum(move2, axis=2), np.nan), s.window_sessions, s.least_sessions))
        ratio = np.ones_like(width)  # the last finished bar compared with its usual width
        ratio[:, :, 1:] = np.minimum(width[:, :, :-1] / usual_width[:, :, :-1], s.wild_cap)
        wild = s.wild_constant + s.wild_slope * ratio
        # The cost of a bar is needed before the bar starts, so its price step is measured against the last price before it.
        last_price = np.concatenate([t.before[:, :, None], t.close[:, :, :-1]], axis=2)
        half = np.maximum(base[:, :, None] * curve * wild, s.floor_ticks * t.tick[:, :, None] / last_price)
        impact = (s.impact * day_move * np.sqrt(order_value / day_rupees))[:, :, None]
        delay = s.delay_share * usual_move * np.sqrt(s.delay_seconds / 300)
        last_rupees = np.full_like(rupees, np.nan)
        last_rupees[:, :, 1:] = rupees[:, :, :-1]
        room = s.most_of_bar * np.fmin(last_rupees, usual_rupees)
        far = np.fmax(s.lone_least_pct / 100, s.lone_times * usual_width)
        above = t.high / np.maximum(t.open, t.close) - 1 > far
        below = 1 - t.low / np.minimum(t.open, t.close) > far
        lone = np.where(good, above + 2 * below, 0).astype(np.int64)
    if favourable:
        return Costs(
            half, half, half, np.where(np.isfinite(half), np.inf, np.nan), base, lone, t.late is not None, 0.0, 0.0, s.band
        )
    leave = s.market_factor * half + impact
    return Costs(
        enter=leave if t.late is not None else leave + delay,
        leave=leave,
        stop=s.stop_factor * half + impact,
        room=room,
        half_spread=base,
        lone=lone,
        measured_delay=t.late is not None,
        stop_share_to_extreme=s.stop_share_to_extreme,
        target_through=s.target_through_bps / 1e4,
        band=s.band,
    )


def describe(c: Costs, t: Tables, slots: dict[str, tuple[int, int]] | None = None) -> dict[str, dict[str, float]]:
    """Median costs in hundredths of a percent by time of day, for reports."""
    parts = slots or {
        "09:20 to 09:45": (1, 6),
        "09:45 to 10:15": (6, 12),
        "10:15 to 15:00": (12, LAST_MEASURED),
        "15:00": (69, 70),
    }
    out = {}
    for name, (a, b) in parts.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out[name] = {k: round(float(np.nanmedian(getattr(c, k)[:, :, a:b]) * 1e4), 2) for k in ("enter", "stop", "leave")}
    return out


__all__ = [
    "LAST_MEASURED",
    "Costs",
    "FillSettings",
    "describe",
    "good_bars",
    "load_fills",
    "measure",
    "minute_of",
    "trailing_mean",
]
