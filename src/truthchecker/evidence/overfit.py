"""Two well-known measures of overfitting. They are shown, they do not decide (DECISIONS 45).

Probability of backtest overfitting (Bailey, Borwein, Lopez de Prado and Zhu 2017): cut the days into S blocks, take every way of
choosing half of them, find the best setting there and see where it ranks on the other half. The measure is the share of splits in
which it ends in the lower half. It is about 0.5 when nothing works and also when everything works equally well: it only says
whether the choice between the settings means anything. The chance that the chosen setting loses on the other half is shown with
it.

Deflated Sharpe ratio (Bailey and Lopez de Prado 2014): the chance that the true Sharpe ratio is above what the best of N worthless
tries would show. It assumes independent days and tries, so it can get easier when copies are tried.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np
from scipy import stats

from truthchecker.data.raw import Floats

EULER = 0.5772156649015329


@dataclass(frozen=True)
class Overfit:
    probability: float
    loses: float  # share of splits in which the chosen setting loses on the other half
    splits: int
    differs: int  # settings that are not near copies of another one


def overfit(x: Floats, parts: int = 16) -> Overfit | None:
    """None with fewer than two settings that ever traded."""
    x = x[:, x.std(axis=0) > 0] if x.size else x
    if x.shape[1] < 2 or parts % 2 or len(x) < 2 * parts:
        return None
    cut = [np.asarray(p) for p in np.array_split(np.arange(len(x)), parts)]
    n = np.array([len(p) for p in cut], dtype=float)
    first = np.stack([x[p].sum(axis=0) for p in cut])
    second = np.stack([(x[p] ** 2).sum(axis=0) for p in cut])
    chosen_low = lost = splits = 0
    for half in itertools.combinations(range(parts), parts // 2):
        inside = np.zeros(parts, bool)
        inside[list(half)] = True
        a, b = (_sharpe(n[k].sum(), first[k].sum(axis=0), second[k].sum(axis=0)) for k in (inside, ~inside))
        k = int(np.argmax(a))
        rank = int((b <= b[k] + 1e-12).sum()) / (x.shape[1] + 1)
        chosen_low += rank <= 0.5
        lost += bool(first[~inside].sum(axis=0)[k] < 0)
        splits += 1
    c = np.corrcoef(x, rowvar=False)
    near = np.triu(c > 0.95, 1).any(axis=0)
    return Overfit(chosen_low / splits, lost / splits, splits, int((~near).sum()))


def _sharpe(n: float, s: Floats, s2: Floats) -> Floats:
    mean = s / n
    var = (s2 - n * mean**2) / (n - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(var > 0, mean / np.sqrt(np.maximum(var, 0)), -np.inf)


def expected_best(tries: int, variance: float) -> float:
    """Sharpe ratio the best of `tries` worthless rules is expected to show, given the variance of their Sharpe ratios."""
    if tries < 2 or variance <= 0:
        return 0.0
    z = stats.norm.ppf
    return math.sqrt(variance) * float((1 - EULER) * z(1 - 1 / tries) + EULER * z(1 - 1 / (tries * math.e)))


def sharpe_probability(sharpe: float, above: float, days: int, skew: float, kurtosis: float) -> float:
    """Chance that the true daily Sharpe ratio is above a value, allowing for skewness and fat tails (3 = normal)."""
    spread = 1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe**2
    return float(stats.norm.cdf((sharpe - above) * math.sqrt(days - 1) / math.sqrt(spread))) if spread > 0 else math.nan


def deflated_sharpe(x: Floats, tries: int, variance: float) -> float:
    """For one series of daily results."""
    sd = float(x.std(ddof=1))
    if not sd > 0:
        return 0.0
    sharpe = float(x.mean()) / sd
    return sharpe_probability(
        sharpe, expected_best(tries, variance), len(x), float(stats.skew(x)), float(stats.kurtosis(x, fisher=False))
    )


__all__ = ["Overfit", "deflated_sharpe", "expected_best", "overfit", "sharpe_probability"]
