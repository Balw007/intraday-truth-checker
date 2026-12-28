"""Invented markets, minute by minute, for testing the machinery where the right answer is known. Never evidence about real prices.

Prices wander at random with a part that all stocks share, days of different liveliness, more movement at the open, overnight
gaps and a five-paise grid. A pattern can be planted on purpose.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date

import numpy as np

from truthchecker.core.errors import DataError
from truthchecker.core.sessions import BAR_MIN, OPEN_MIN, SLOTS
from truthchecker.data.raw import EPOCH, Bools, Floats, Raw
from truthchecker.data.tables import NO_FAULT, Late, Tables

MINUTES_A_DAY = SLOTS * BAR_MIN
INDUSTRIES = ("Finance", "IT", "Energy", "Materials", "Consumer")


@dataclass(frozen=True)
class Planted:
    """After a stock closes outside its first `bars` bars, its price drifts on by `bps` over the next `minutes` minutes."""

    bps: float
    bars: int = 3
    minutes: int = 60
    where: Callable[[Floats, tuple[date, ...]], Bools] | None = None  # (liveliness of each day, days) -> which stock-days
    fade: bool = False  # drift back instead of on


def invent(
    days: tuple[date, ...],
    stocks: int = 10,
    seed: int = 1,
    bar_bps: float = 14.0,
    shared: float = 0.35,
    drift_bps_a_day: float = 0.0,
    planted: Planted | None = None,
    minute_history: bool = True,
) -> Tables:
    """`bar_bps`: usual move of a five-minute bar. `shared`: part of the variance that all stocks have in common."""
    rng = np.random.default_rng(seed)
    n, d, m = stocks, len(days), MINUTES_A_DAY
    lively = np.empty(d)  # each day's movement compared with a usual day, similar from one day to the next
    x = 0.0
    for j in range(d):
        x = 0.9 * x + rng.normal(0, 0.15)
        lively[j] = np.exp(x)
    shape = 1 + 1.2 * np.exp(-np.arange(m) / 20) + 0.25 * np.exp(-(m - 1 - np.arange(m)) / 20)
    shape /= np.sqrt((shape**2).mean())
    size = bar_bps / 1e4 / np.sqrt(BAR_MIN) * lively[:, None] * shape
    noise = np.sqrt(shared) * rng.standard_normal((1, d, m)) + np.sqrt(1 - shared) * rng.standard_normal((n, d, m))
    steps = noise * size + drift_bps_a_day / 1e4 / m
    if planted is not None:
        on = np.ones((n, d), bool) if planted.where is None else np.broadcast_to(planted.where(lively, days), (n, d))
        _plant(steps, planted, on)
    path = np.cumsum(steps, axis=2)
    night = np.sqrt(0.5) * rng.normal(0, 0.006, (1, d)) + np.sqrt(0.5) * rng.normal(0, 0.006, (n, d))
    level = np.log(rng.uniform(300, 3000, n))[:, None] + np.cumsum(night + np.c_[np.zeros(n), path[:, :-1, -1]], axis=1)
    close = np.exp(level[:, :, None] + path)
    opens = np.concatenate([np.exp(level)[:, :, None], close[:, :, :-1]], axis=2)
    wiggle = np.abs(rng.standard_normal((2, n, d, m))) * size * 0.35
    grid = 0.05
    o, c = (np.round(x / grid) * grid for x in (opens, close))
    high = np.maximum(np.round(np.maximum(o, c) * (1 + wiggle[0]) / grid) * grid, np.maximum(o, c))
    low = np.minimum(np.round(np.minimum(o, c) * (1 - wiggle[1]) / grid) * grid, np.minimum(o, c))
    shares = np.round(rng.lognormal(0, 0.6, (n, d, m)) * shape * lively[:, None] * 4e7 / BAR_MIN / o) + 1
    by_bar = (n, d, SLOTS, BAR_MIN)
    o5, h5, l5, c5, v5 = (x.reshape(by_bar) for x in (o, high, low, c, shares))
    late = Late(_paise(o5[..., 1]), _paise(h5[..., 1:].max(3)), _paise(l5[..., 1:].min(3))) if minute_history else None
    before = np.c_[np.full(n, np.nan), _paise(c5[:, :-1, -1, -1])]
    flat = np.ones((n, d))
    return Tables(
        days, tuple(f"FAKE{i}" for i in range(n)), tuple(INDUSTRIES[i % len(INDUSTRIES)] for i in range(n)), _paise(o5[..., 0]),
        _paise(h5.max(3)), _paise(l5.min(3)), _paise(c5[..., -1]), v5.sum(3), np.full((n, d), NO_FAULT, np.int64), before, flat,
        np.ones((n, d), bool), flat * grid, flat * grid, np.ones((d, SLOTS), bool), late,
    )  # fmt: skip


def _plant(steps: Floats, p: Planted, on: Bools) -> None:
    """Adds the drift in place, minute by minute, using only what has already happened."""
    n, d, m = steps.shape
    first = p.bars * BAR_MIN
    opening = np.cumsum(steps[:, :, :first], axis=2)
    top, bottom = np.maximum(opening.max(2), 0), np.minimum(opening.min(2), 0)
    level = opening[:, :, -1].copy()
    left, way = np.zeros((n, d)), np.zeros((n, d))
    done = ~on
    for i in range(first, m):
        steps[:, :, i] += np.where(left > 0, way * p.bps / 1e4 / p.minutes, 0)
        left = np.maximum(left - 1, 0)
        level += steps[:, :, i]
        if (i + 1) % BAR_MIN == 0:
            out = np.where(level > top, 1, np.where(level < bottom, -1, 0)) * ~done
            way = np.where(out != 0, -out if p.fade else out, way)
            left = np.where(out != 0, p.minutes, left)
            done |= out != 0


def _paise(x: Floats) -> Floats:
    return np.round(x * 100) / 100


def as_raw(t: Tables, symbol: str) -> Raw:
    """Five-minute bars of one stock in the form a price service sends them."""
    i = t.stock(symbol)
    start = (t.ordinals[:, None] - EPOCH) * 1440 + OPEN_MIN + np.arange(SLOTS) * BAR_MIN
    keep = np.isfinite(t.close[i])
    return Raw(symbol, BAR_MIN, start[keep], *(getattr(t, k)[i][keep] for k in ("open", "high", "low", "close", "volume")))


def minutes_of(t: Tables, symbol: str, day: int) -> Raw:
    """One-minute bars of one day that add up to its five-minute bars and meet the prices a minute after each bar's start."""
    if t.late is None:
        raise DataError("invent the market with minute_history to get its minutes")
    i = t.stock(symbol)
    o, h, lo, c, v = (getattr(t, k)[i, day] for k in ("open", "high", "low", "close", "volume"))
    at, up, down = (getattr(t.late, k)[i, day] for k in ("open", "high", "low"))
    n = len(o)
    first_high = np.where(h > up, h, np.maximum(o, np.minimum(at, h)))
    first_low = np.where(lo < down, lo, np.minimum(o, np.maximum(at, lo)))
    first_close = np.clip(at, first_low, first_high)
    opens = np.stack([o, at, at, at, at], axis=1)
    highs = np.stack([first_high, up, at, at, np.maximum(at, c)], axis=1)
    lows = np.stack([first_low, down, at, at, np.minimum(at, c)], axis=1)
    closes = np.stack([first_close, at, at, at, c], axis=1)
    part = np.floor(v / 5)
    volume = np.stack([v - 4 * part, part, part, part, part], axis=1)
    start = (t.days[day].toordinal() - EPOCH) * 1440 + OPEN_MIN + np.arange(n * BAR_MIN)
    cols = [x.reshape(-1) for x in (opens, highs, lows, closes, volume)]
    return Raw(symbol, 1, start.astype(np.int64), *cols)
