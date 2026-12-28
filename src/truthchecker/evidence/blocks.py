"""Is a daily result better than luck? A studentised circular block bootstrap (Politis and Romano 1992; Hall 1992).

One observation is one day of the account, in any unit. The days are laid on a circle and cut into blocks of L neighbouring
days, because a good day is more often followed by another one than pure chance would have it.

    b       = round(T / L), at least 2         number of blocks drawn
    S[t]    = X[t] + ... + X[t+L-1]            sum of the L days from t on, wrapping round
    m       = mean of X
    error   = sqrt(mean((S - L m)^2) / b) / L
    t       = m / error
    a draw: b starts chosen at random, m* and error* worked out from those blocks alone, t* = (m* - m) / error*
    p       = (1 + number of draws with t* >= t) / (1 + number of draws)

With several rules, a draw uses the same days for all of them and counts if the best t* of all rules reaches t. That is the
price of having tried them all (White 2000; Romano and Wolf 2005). Copies of a rule cost nothing, different ideas do. Rules that
clearly lose are left out of the best, otherwise trying junk would hide a good rule (Hansen 2005).

What it cannot see: a loss that has not happened yet, and tries that were never written down.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import stats

from truthchecker.core.errors import InvalidRun
from truthchecker.data.raw import Bools, Floats, Ints

CHUNK = 500  # draws worked out at a time


@dataclass(frozen=True)
class Blocks:
    """Mean and error of every column of a table of daily results (days x rules)."""

    days: int
    length: int
    count: int  # blocks per draw
    mean: Floats
    error: Floats
    t: Floats  # minus infinity for a rule that never did anything
    sums: Floats

    def bound(self, level: float) -> Floats:
        """The mean is below this with the given certainty, for example 0.975."""
        return np.asarray(self.mean + float(stats.t.ppf(level, self.count - 1)) * self.error)


def blocks(x: Floats, length: int) -> Blocks:
    x = np.asarray(x, dtype=np.float64)
    x = x[:, None] if x.ndim == 1 else x
    days = len(x)
    if days < 2 * length:
        raise InvalidRun(f"{days} days are too few for blocks of {length}")
    if not np.isfinite(x).all():
        raise InvalidRun("a daily result is missing or not a number")
    count = max(2, round(days / length))
    c = np.vstack([np.zeros((1, x.shape[1])), np.cumsum(np.vstack([x, x[: length - 1]]), axis=0)])
    sums = c[length:] - c[:-length]
    mean = x.mean(axis=0)
    error = np.sqrt(((sums - length * mean) ** 2).mean(axis=0) / count) / length
    still = error <= 1e-12 * np.maximum(np.abs(x).max(axis=0), 1e-300)
    if np.any(still & (np.abs(x).max(axis=0) > 0)):
        raise InvalidRun("a rule has the same result every day, which no real rule has")
    with np.errstate(invalid="ignore", divide="ignore"):
        t = np.where(still, -np.inf, mean / error)
    return Blocks(days, length, count, mean, np.where(still, 0.0, error), t, sums)


def draw_starts(days: int, count: int, draws: int, seed: int) -> Ints:
    return np.random.default_rng(seed).integers(0, days, (draws, count))


def drawn_t(b: Blocks, starts: Ints) -> Floats:
    """t* of every draw and rule (draws x rules). A draw whose blocks are all equal says nothing and counts as the worst case."""
    n, days = len(starts), b.days
    weights = np.bincount((starts + days * np.arange(n)[:, None]).ravel(), minlength=n * days).reshape(n, days).astype(np.float64)
    first, second = weights @ b.sums / b.count, weights @ (b.sums * b.sums) / b.count
    spread = np.maximum(second - first**2, 0.0) * b.count / (b.count - 1)
    away = first / b.length - b.mean
    with np.errstate(invalid="ignore", divide="ignore"):
        out = away / (np.sqrt(spread / b.count) / b.length)
    flat = spread <= 1e-18 * np.maximum(second, 1e-300)
    return np.where(flat, np.where(away > 0, np.inf, np.where(away < 0, -np.inf, 0.0)), out)


@dataclass(frozen=True)
class Luck:
    """How easily chance alone reaches a rule's result."""

    alone: float  # as if it were the only rule ever tried
    corrected: float  # allowing for everything tried
    t: float
    compared: int  # rules in the maximum, this one included
    clear_losers: int
    by_number: int  # rules without a usable series


def luck(rule: Floats, others: Floats | None, lost: int, length: int, draws: int, seed: int, leave_out: float = -2.0) -> Luck:
    """`others`: daily results of everything else ever tried (days x rules). `lost`: how many tries have no usable series; each of
    them counts in full (Bonferroni)."""
    rule = np.asarray(rule, dtype=np.float64)
    table = rule[:, None] if others is None or not others.size else np.column_stack([rule, others])
    b = blocks(table, length)
    if not np.isfinite(b.t[0]):
        return Luck(1.0, 1.0, float("-inf"), 1, 0, lost)
    inside = b.t >= leave_out
    inside[0] = True
    starts = draw_starts(b.days, b.count, draws, seed)
    alone = best = 0
    kept = Blocks(b.days, b.length, b.count, b.mean[inside], b.error[inside], b.t[inside], b.sums[:, inside])
    for k in range(0, draws, CHUNK):
        ts = drawn_t(kept, starts[k : k + CHUNK])
        alone += int((ts[:, 0] >= b.t[0] - 1e-12).sum())
        best += int((ts.max(axis=1) >= b.t[0] - 1e-12).sum())
    p_alone, p_best = (1 + alone) / (draws + 1), (1 + best) / (draws + 1)
    return Luck(p_alone, min(1.0, p_best + lost * p_alone), float(b.t[0]), int(inside.sum()), int((~inside).sum()), lost)


def luck_of_all(table: Floats, length: int, draws: int, seed: int, leave_out: float = -2.0) -> tuple[Bools, Floats, Floats]:
    """What `luck` says about every column when all others stand against it, from one set of draws: whether the column is in the
    maximum, its chance alone, and its chance against the best of all, both without tries that have no series."""
    b = blocks(table, length)
    inside = b.t >= leave_out
    starts = draw_starts(b.days, b.count, draws, seed)
    alone, best = np.zeros(table.shape[1]), np.zeros(table.shape[1])
    for k in range(0, draws, CHUNK):
        ts = drawn_t(b, starts[k : k + CHUNK])
        top = ts[:, inside].max(axis=1, initial=-np.inf)[:, None]
        alone += (ts >= b.t - 1e-12).sum(axis=0)
        best += (np.maximum(ts, top) >= b.t - 1e-12).sum(axis=0)
    return inside, (1 + alone) / (draws + 1), (1 + best) / (draws + 1)


def usable(x: Floats, active: Bools, length: int, least_days: int, least_blocks: float) -> bool:
    """Whether a series has enough days with trades for the draws to mean anything."""
    parts = [bool(a.any()) for a in np.array_split(active, max(1, round(len(x) / length)))]
    return int(active.sum()) >= least_days and sum(parts) >= least_blocks * len(parts)


def holm(p: Sequence[float], level: float) -> list[bool]:
    """Which of several tests pass when they share one level (Holm 1979): the smallest p must pass level / n, the next level / (n-1)."""
    out = [False] * len(p)
    for rank, k in enumerate(sorted(range(len(p)), key=lambda i: p[i])):
        if not p[k] <= level / (len(p) - rank):
            break
        out[k] = True
    return out


__all__ = ["Blocks", "Luck", "blocks", "draw_starts", "drawn_t", "holm", "luck", "luck_of_all", "usable"]
