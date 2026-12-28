"""All trades of a run as columns, small enough to keep for every setting of a search."""

from __future__ import annotations

import csv
import io
from collections.abc import Sequence
from dataclasses import dataclass, fields
from datetime import date

import numpy as np

from truthchecker.core.sessions import BAR_MIN, OPEN_MIN
from truthchecker.core.settings import show_clock
from truthchecker.data.raw import Bools, Floats, Ints
from truthchecker.data.tables import Tables
from truthchecker.trading.charges import ITEMS
from truthchecker.trading.engine import Trade

REASONS = ("stop", "target", "condition", "time", "square-off", "daily loss", "price fault", "no more prices")


@dataclass(frozen=True)
class Book:
    """Rupees throughout, except where another unit is named."""

    stock: Ints
    day: Ints
    side: Ints
    shares: Ints
    entry_bar: Ints
    exit_bar: Ints
    entry: Floats  # simulated fill
    exit: Floats
    entry_expected: Floats
    exit_expected: Floats
    charges: Floats  # (trade, item)
    reason: Ints  # place in REASONS
    doubtful: Bools  # stop and target in one bar, or closed because prices could not be trusted
    signal: Ints  # number of the signal

    def __len__(self) -> int:
        return len(self.stock)

    @classmethod
    def of(cls, trades: Sequence[Trade]) -> Book:
        def ints(k: str) -> Ints:
            return np.array([getattr(t, k) for t in trades], dtype=np.int64)

        def floats(k: str) -> Floats:
            return np.array([getattr(t, k) for t in trades], dtype=np.float64)

        return cls(
            ints("stock"), ints("day"), ints("side"), ints("shares"), ints("entry_bar"), ints("exit_bar"),
            floats("entry_price"), floats("exit_price"), floats("entry_expected"), floats("exit_expected"),
            np.array([t.charges for t in trades], dtype=np.float64).reshape(len(trades), len(ITEMS)) / 100,
            np.array([REASONS.index(t.reason) for t in trades], dtype=np.int64),
            np.array([t.doubtful for t in trades], dtype=bool), ints("signal"),
        )  # fmt: skip

    def take(self, keep: Bools | Ints) -> Book:
        return Book(*(getattr(self, f.name)[keep] for f in fields(self)))

    @property
    def value(self) -> Floats:
        """Rupees bought or sold short at the entry."""
        return np.asarray(self.entry * self.shares)

    @property
    def before_costs(self) -> Floats:
        return np.asarray((self.exit_expected - self.entry_expected) * self.side * self.shares)

    @property
    def slippage(self) -> Floats:
        return self.before_costs - (self.exit - self.entry) * self.side * self.shares

    @property
    def fees(self) -> Floats:
        return np.asarray(self.charges.sum(axis=1))

    @property
    def net(self) -> Floats:
        return (self.exit - self.entry) * self.side * self.shares - self.fees

    @property
    def minutes(self) -> Floats:
        """Time in the market. A trade that ends in the bar of its entry counts as half a bar."""
        return np.asarray(np.maximum(self.exit_bar - self.entry_bar, 0.5) * BAR_MIN)

    def per_day(self, x: Floats, days: int) -> Floats:
        return np.asarray(np.bincount(self.day, weights=x, minlength=days))

    def held(self, days: int, slots: int = 75) -> Floats:
        """Rupees in the market in every bar: (day, bar)."""
        change = np.zeros((days, slots + 1))
        np.add.at(change, (self.day, self.entry_bar), self.value)
        np.add.at(change, (self.day, np.maximum(self.exit_bar, self.entry_bar + 1)), -self.value)
        return np.asarray(np.cumsum(change, axis=1)[:, :slots])


HEADER = (
    "date", "stock", "side", "shares", "entry time", "entry price expected", "entry price", "exit time", "exit price expected",
    "exit price", "reason", "minutes", "result before costs", "slippage", *ITEMS, "net", "net bps of value", "doubtful",
)  # fmt: skip


def as_csv(b: Book, t: Tables, days: Sequence[date] | None = None) -> str:
    """Every trade with all its parts, for a spreadsheet."""
    days = days or t.days
    out = io.StringIO()
    w = csv.writer(out, lineterminator="\n")
    w.writerow(HEADER)
    value, before, slip, net, minutes = b.value, b.before_costs, b.slippage, b.net, b.minutes
    for k in np.lexsort((b.stock, b.entry_bar, b.day)).tolist():
        w.writerow([
            days[int(b.day[k])].isoformat(), t.symbols[int(b.stock[k])], "buy" if b.side[k] > 0 else "sell short", int(b.shares[k]),
            show_clock(OPEN_MIN + BAR_MIN * int(b.entry_bar[k])), f"{b.entry_expected[k]:.2f}", f"{b.entry[k]:.2f}",
            show_clock(OPEN_MIN + BAR_MIN * int(b.exit_bar[k])), f"{b.exit_expected[k]:.2f}", f"{b.exit[k]:.2f}",
            REASONS[int(b.reason[k])], f"{minutes[k]:g}", f"{before[k]:.2f}", f"{slip[k]:.2f}",
            *(f"{c:.2f}" for c in b.charges[k]), f"{net[k]:.2f}", f"{net[k] / value[k] * 1e4:.1f}", "yes" if b.doubtful[k] else "",
        ])  # fmt: skip
    return out.getvalue()


__all__ = ["REASONS", "Book", "as_csv"]
