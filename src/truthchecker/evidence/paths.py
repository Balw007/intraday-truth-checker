"""How deep could it have fallen? Years put together from blocks of days that really happened, in another order.

This shows what the same days in another order would have done to the account. It does not show days worse than any in the record,
nor a market that changes. Those are covered by the added bad day and the scenarios.
"""

from __future__ import annotations

import numpy as np

from truthchecker.data.raw import Floats, Ints


def worst_fall(x: Floats) -> float:
    """Largest fall of the running total below its highest point so far, start included. In the unit of x."""
    total = np.cumsum(x, axis=-1)
    top = np.maximum(np.maximum.accumulate(total, axis=-1), 0.0)
    return float(np.max(top - total, initial=0.0))


def falls(x: Floats, order: Ints) -> Floats:
    """Largest fall of each path. `order`: days of each path (paths x days)."""
    total = np.cumsum(x[order], axis=1)
    top = np.maximum(np.maximum.accumulate(total, axis=1), 0.0)
    return np.asarray((top - total).max(axis=1))


def year_orders(days: int, length: int, year_blocks: int, paths: int, seed: int) -> Ints:
    starts = np.random.default_rng(seed).integers(0, days, (paths, year_blocks))
    return np.asarray((starts[:, :, None] + np.arange(length)).reshape(paths, -1) % days)


def losing_streak(x: Floats) -> int:
    """Longest run of losses in a row."""
    best = run = 0
    for v in x.tolist():
        run = run + 1 if v < 0 else 0
        best = max(best, run)
    return best


__all__ = ["falls", "losing_streak", "worst_fall", "year_orders"]
