"""Results by kind of day.

Each session is put into one kind for each of six questions, with nothing but what was known at 09:15 of that day. This describes
the past. It does not say which kind of day tomorrow will be, and a rule kept only for its good kinds of days is a new rule that
has to prove itself.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from truthchecker.core.errors import ConfigError
from truthchecker.core.sessions import SLOTS
from truthchecker.core.settings import build, read_yaml
from truthchecker.data.raw import Bools, Floats
from truthchecker.data.tables import Tables
from truthchecker.evidence.blocks import luck
from truthchecker.research.thresholds import Test
from truthchecker.trading.fills import trailing_mean


@dataclass(frozen=True)
class Volatility:
    sessions: int
    compared_with: int
    low_below: float
    high_above: float


@dataclass(frozen=True)
class Trend:
    sessions: int
    straight_above: float


@dataclass(frozen=True)
class Trading:
    sessions: int
    compared_with: int
    more_above: float
    less_below: float


@dataclass(frozen=True)
class Gap:
    large_above: float


@dataclass(frozen=True)
class Breadth:
    sessions: int
    strong_above: float
    weak_below: float


@dataclass(frozen=True)
class Unusual:
    times: float


@dataclass(frozen=True)
class Kinds:
    version: int
    fixed_on: date
    volatility: Volatility
    trend: Trend
    trading: Trading
    gap: Gap
    breadth: Breadth
    unusual: Unusual

    def __post_init__(self) -> None:
        if self.version != 1 or not 0 < self.volatility.low_below < self.volatility.high_above < 1:
            raise ConfigError("regimes.yaml: expected version 1 and rising limits")


def load_kinds(path: Path) -> Kinds:
    return build(Kinds, read_yaml(path), path.name)


def _last(x: Floats, n: int) -> Floats:
    """Mean of the n values before each day. Unknown until there are n."""
    out = np.full(len(x), np.nan)
    if len(x) > n:
        out[n:] = np.lib.stride_tricks.sliding_window_view(x, n)[:-1].mean(axis=1)
    return out


def _median_before(x: Floats, n: int, skip: int) -> Floats:
    """Median of n values that end `skip` days before each day."""
    out = np.full(len(x), np.nan)
    if len(x) > n + skip:
        out[n + skip :] = np.median(np.lib.stride_tricks.sliding_window_view(x, n)[: len(x) - n - skip], axis=1)
    return out


def classify(t: Tables, k: Kinds) -> dict[str, dict[str, Bools]]:
    """For every question the kinds of days, each as a mark per session. A session whose kind is not known yet has no mark."""
    whole = t.fault >= SLOTS
    with warnings.catch_warnings(), np.errstate(invalid="ignore", divide="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)

        def market(x: Floats, use: Bools) -> Floats:
            return np.asarray(np.nanmean(np.where(use & t.member, x, np.nan), axis=0))

        size = market((np.nanmax(t.high, axis=2) - np.nanmin(t.low, axis=2)) / t.close[:, :, -1], whole)
        step = market(t.close[:, :, -1] / t.before - 1, whole)
        rupees = market(np.nansum(t.close * t.volume, axis=2), whole)
        gap = 100 * market(t.open[:, :, 0] / t.before - 1, t.fault > 0)
        level = np.where(whole, t.close[:, :, -1] * t.footing, np.nan)
        mean = trailing_mean(level, k.breadth.sessions, math.ceil(0.8 * k.breadth.sessions))
        above = np.full(t.fault.shape, np.nan)
        above[:, 1:] = np.where(np.isfinite(mean[:, 1:]) & np.isfinite(level[:, :-1]), level[:, :-1] > mean[:, 1:], np.nan)
        breadth = market(above, np.isfinite(above))
        v = k.volatility
        calm = _last(size, v.sessions)
        rank = np.full(len(calm), np.nan)
        for j in range(len(calm)):
            past = calm[max(0, j - v.compared_with) : j]
            past = past[np.isfinite(past)]
            if len(past) >= v.compared_with // 2:
                rank[j] = (past < calm[j]).mean()
        way, path = _last(step, k.trend.sessions), _last(np.abs(step), k.trend.sessions)
        straight = np.abs(way) / path > k.trend.straight_above
        flow = _last(rupees, k.trading.sessions) / _median_before(rupees, k.trading.compared_with, k.trading.sessions)
        wild = np.r_[np.nan, size[:-1]] / _last(np.r_[np.nan, size[:-1]], 20)
    is_known = np.isfinite
    return {
        "How much prices moved lately": {
            "calm": is_known(rank) & (rank < v.low_below), "usual": is_known(rank) & (rank >= v.low_below) & (rank <= v.high_above),
            "wild": is_known(rank) & (rank > v.high_above),
        },
        "Direction of the last month": {
            "rising": is_known(way) & straight & (way > 0), "falling": is_known(way) & straight & (way < 0), "sideways": is_known(way) & ~straight,
        },
        "Trading lately": {
            "more than usual": is_known(flow) & (flow > k.trading.more_above), "less than usual": is_known(flow) & (flow < k.trading.less_below),
            "usual": is_known(flow) & (flow >= k.trading.less_below) & (flow <= k.trading.more_above),
        },
        "First price of the day": {
            "jump up": is_known(gap) & (gap > k.gap.large_above), "jump down": is_known(gap) & (gap < -k.gap.large_above),
            "no jump": is_known(gap) & (np.abs(gap) <= k.gap.large_above),
        },
        "Stocks above their 50-day average": {
            "most": is_known(breadth) & (breadth > k.breadth.strong_above), "few": is_known(breadth) & (breadth < k.breadth.weak_below),
            "about half": is_known(breadth) & (breadth >= k.breadth.weak_below) & (breadth <= k.breadth.strong_above),
        },
        "The day before": {
            "very wild": is_known(wild) & (wild > k.unusual.times), "ordinary": is_known(wild) & (wild <= k.unusual.times),
        },
    }  # fmt: skip


def by_kind(x: Floats, value: Floats, kinds: dict[str, dict[str, Bools]], th: Test) -> list[dict[str, Any]]:
    """Results of one rule in every kind of day, and whether they differ from the other days by more than chance would do, allowing
    for the number of kinds looked at. `x`, `value`: result and money traded per session, as parts of the capital."""
    rows: list[dict[str, Any]] = []
    apart: list[tuple[int, Floats]] = []
    for question, cells in kinds.items():
        for name, on in cells.items():
            n = int(on.sum())
            row = {"question": question, "kind": name, "sessions": n, "a_day": None, "bps": None, "differs": None}
            if n >= 20:
                row["a_day"] = float(x[on].mean())
                row["bps"] = float(x[on].sum() / value[on].sum() * 1e4) if value[on].sum() > 0 else None
            if n >= 60 and len(x) - n >= 60 and x[on].std() > 0:
                share = n / len(x)
                apart.append(
                    (len(rows), np.where(on, x / share, -x / (1 - share)))
                )  # its mean is the difference of the two means
            rows.append(row)
    if apart:
        both = np.column_stack([d for _, d in apart] + [-d for _, d in apart])
        for k, (at, d) in enumerate(apart):
            p = [
                luck(s, np.delete(both, c, axis=1), 0, th.block_days, 1999, th.seed, float("-inf")).corrected
                for s, c in ((d, k), (-d, k + len(apart)))
            ]
            rows[at]["differs"] = min(1.0, min(p))
    return rows


__all__ = ["Kinds", "by_kind", "classify", "load_kinds"]
