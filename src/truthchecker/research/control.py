"""What simply holding the same stocks at the same times of day would have earned.

Shares of large companies drift, and a list of companies that did well drifts more. A rule that only buys at a good time of day
earns this drift without knowing anything. For every trade the control takes the average move of the same stock between the same
two bars over all sessions, on the same side. What is left of the rule's profit after that is what its conditions add.
"""

from __future__ import annotations

import warnings

import numpy as np

from truthchecker.core.sessions import SLOTS
from truthchecker.data.raw import Bools, Floats
from truthchecker.data.tables import Tables
from truthchecker.trading.book import Book


class PlainExposure:
    def __init__(self, t: Tables, allowed: Bools):
        """`allowed`: (stock, day) that may be traded."""
        self._t, self._allowed = t, allowed & t.member
        self._moves: dict[int, Floats] = {}

    def moves(self, stock: int) -> Floats:
        """Average move from the first price of bar a to the first price of bar z, over all sessions: (a, z)."""
        if stock not in self._moves:
            t = self._t
            good = np.arange(SLOTS) < t.fault[stock][:, None]
            o = np.where(good & self._allowed[stock][:, None], t.open[stock], np.nan)
            out = np.zeros((SLOTS, SLOTS))
            with warnings.catch_warnings(), np.errstate(invalid="ignore"):
                warnings.simplefilter("ignore", RuntimeWarning)
                for a in range(SLOTS):
                    out[a, a:] = np.nanmean(o[:, a:] / o[:, a : a + 1] - 1, axis=0)
            self._moves[stock] = np.nan_to_num(out)
        return self._moves[stock]

    def expected(self, b: Book, days: int) -> Floats:
        """Rupees per session that the same positions would have earned on an average day, before costs."""
        out = np.zeros(len(b))
        for stock in np.unique(b.stock).tolist():
            at = b.stock == stock
            out[at] = self.moves(stock)[b.entry_bar[at], b.exit_bar[at]]
        return b.per_day(out * b.side * b.value, days)


__all__ = ["PlainExposure"]
