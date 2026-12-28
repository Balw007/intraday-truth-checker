"""Choosing settings the way it would have happened: on the past only, then trading the next quarter with them.

For each calendar quarter every setting is judged by its daily Sharpe ratio (mean / standard deviation) on all earlier days except
the last few. The best one trades the quarter, or nothing if even the best had lost. The quarters joined together are one series,
and that series is what the later checks look at. The same choice on all days gives the setting that may go on to unseen days.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

import numpy as np

from truthchecker.core.errors import InvalidRun
from truthchecker.data.raw import Floats, Ints


@dataclass(frozen=True)
class Fold:
    name: str
    train_end: int  # first day that is no longer looked at
    first: int  # test days: first ... end - 1
    end: int
    chosen: int | None  # setting, None if even the best had lost
    score: float  # its daily Sharpe ratio on the training days


@dataclass(frozen=True)
class Walk:
    folds: tuple[Fold, ...]
    final: int | None  # the choice on all days
    final_score: float

    @property
    def days(self) -> Ints:
        return np.arange(self.folds[0].first, self.folds[-1].end)

    def join(self, x: Floats) -> Floats:
        """The quarters of the chosen settings one after the other, from a table days x settings. Days without a choice are zero."""
        parts = [np.zeros(f.end - f.first) if f.chosen is None else x[f.first : f.end, f.chosen] for f in self.folds]
        return np.concatenate(parts)

    @property
    def used(self) -> list[int]:
        """Settings that traded at least one quarter, and the final one."""
        return sorted(
            {f.chosen for f in self.folds if f.chosen is not None} | ({self.final} if self.final is not None else set())
        )


def daily_sharpe(x: Floats) -> Floats:
    """Mean / standard deviation of each column. Minus infinity for a column that never moves."""
    sd = x.std(axis=0, ddof=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(sd > 0, x.mean(axis=0) / sd, -np.inf)


def _best(x: Floats) -> tuple[int | None, float]:
    s = daily_sharpe(x)
    k = int(np.argmax(s))  # of equal ones the first, in the fixed order of the settings
    return (k if s[k] > 0 else None), float(s[k])


def walk_forward(x: Floats, days: tuple[date, ...], first_test: date, skip: int) -> Walk:
    if x.ndim != 2 or len(x) != len(days) or not x.shape[1]:
        raise InvalidRun("walk-forward needs one row per day and one column per setting")
    if not np.isfinite(x).all():
        raise InvalidRun("a daily result is missing or not a number")
    quarters: dict[tuple[int, int], list[int]] = {}
    for j, d in enumerate(days):
        if d >= first_test:
            quarters.setdefault((d.year, (d.month - 1) // 3 + 1), []).append(j)
    folds = []
    for (year, q), at in quarters.items():
        end = at[0] - skip
        if end < 60:
            raise InvalidRun(f"only {max(end, 0)} days to choose from before {year} Q{q}")
        chosen, score = _best(x[:end])
        folds.append(Fold(f"{year} Q{q}", end, at[0], at[-1] + 1, chosen, score))
    if not folds:
        raise InvalidRun("there is no quarter to test")
    final, score = _best(x[: len(days) - skip])
    return Walk(tuple(folds), final, score)


__all__ = ["Fold", "Walk", "daily_sharpe", "walk_forward"]
