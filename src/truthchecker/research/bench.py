"""The test bench: prices, costs and account that stay the same for every setting of an experiment."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date
from functools import cached_property

import numpy as np

from truthchecker.core.errors import DataError
from truthchecker.core.hashing import digest
from truthchecker.core.sessions import BAR_MIN, OPEN_MIN
from truthchecker.data.checks import coarse_days
from truthchecker.data.dataset import Account, Dataset, Plan
from truthchecker.data.raw import Bools, Floats
from truthchecker.data.tables import Tables
from truthchecker.rules.series import TableSeries
from truthchecker.trading.book import Book
from truthchecker.trading.charges import Charges
from truthchecker.trading.engine import Limits, Signals, run
from truthchecker.trading.fills import Costs, FillSettings, measure

# Ways of paying for an order. `normal` is what a result means. The others answer: and if it were cheaper, or dearer?
NORMAL, DOUBLE, FAVOURABLE = "normal", "twice the slippage", "favourable"


@dataclass(frozen=True)
class Outcome:
    """What the account earned with one setting. Per session of the period, average over the orders of service."""

    net: Floats  # part of the capital
    value: Floats  # rupees bought or sold short, as a part of the capital
    by_order: Floats  # (order of service, session): net, part of the capital
    books: tuple[Book, ...]  # the trades, one book per order of service; `day` counts the sessions of the period
    refused: dict[str, float] = field(default_factory=dict)  # per order of service
    most_used: float = 0.0  # most money in the market at one moment, part of the capital
    stopped_days: float = 0.0

    @property
    def active(self) -> Bools:
        return np.asarray(self.value > 0)

    def by_stock(self, stocks: int, first: int = 0, end: int | None = None) -> Floats:
        """Net result of each stock over sessions first to end-1, in rupees."""
        out = np.zeros(stocks)
        for b in self.books:
            keep = (b.day >= first) & (b.day < (len(self.net) if end is None else end))
            out += np.bincount(b.stock[keep], weights=b.net[keep], minlength=stocks)
        return out / len(self.books)


def limits_of(a: Account) -> Limits:
    """The account in rupees."""
    share = a.capital / 100
    risk = None if a.risk_per_trade_pct is None else a.risk_per_trade_pct * share
    return Limits(
        a.capital, a.per_stock_pct * share, a.per_industry_pct * share, a.per_side_pct * share,
        a.max_positions, a.max_trades_per_day, a.daily_loss_pct * share, risk,
    )  # fmt: skip


def conditions(fills: FillSettings, plan: Plan) -> str:
    """Slippage, account and limits, the terms under which a verdict was reached."""
    return digest([fills, plan.account, plan.square_off, plan.seed])[:16]


class Bench:
    def __init__(self, data: Dataset, charges: Charges, fills: FillSettings, period: str = "development"):
        plan, t = data.plan, data.tables
        self.data, self.plan, self.charges, self.fills, self.t = data, plan, charges, fills, t
        first = plan.development[0] if period == "development" else plan.holdout[0]
        inside = [j for j, d in enumerate(t.days) if d >= first]
        self.start = inside[0] + (plan.warm_up_sessions if period == "development" else 0)
        self.period = period
        self.days: tuple[date, ...] = t.days[self.start :]
        if len(self.days) < 2:
            raise DataError(f"dataset {data.id} has no {period} days to test on")
        self.capital = plan.account.capital
        self.limits = limits_of(plan.account)
        self.flat_bar = (plan.square_off - OPEN_MIN) // BAR_MIN
        self.series = TableSeries(t)
        self.allowed = self.tradable(t)
        self._costs: dict[str, Costs] = {}

    def tradable(self, t: Tables) -> Bools:
        """Stock-days on which signals count: after the warm-up, and not where the data is too coarse."""
        return np.stack([~coarse_days(t, i) for i in range(len(t.symbols))]) & (np.arange(len(t.days)) >= self.start)

    @cached_property
    def fingerprint(self) -> str:
        """Everything about the bench that changes results."""
        return digest({
            "data": self.data.id, "period": self.period, "charges": self.charges.numbers(self.days[-1]), "fills": self.fills,
            "account": self.plan.account, "square_off": self.plan.square_off, "seed": self.plan.seed, "warm_up": self.plan.warm_up_sessions,
        })  # fmt: skip

    @cached_property
    def calendar(self) -> str:
        """Results can only be compared if they are about the same sessions."""
        return digest(list(self.days))[:16]

    def costs(self, kind: str = NORMAL) -> Costs:
        if kind not in self._costs:
            order = self.limits.per_stock
            c = measure(self.t, self.fills, order, favourable=kind == FAVOURABLE)
            self._costs[kind] = c.times(self.stress) if kind == DOUBLE else c
        return self._costs[kind]

    stress = 2.0

    def trade(
        self,
        signals: Signals,
        kind: str = NORMAL,
        costs: Costs | None = None,
        limits: Limits | None = None,
        orders: int | None = None,
    ) -> Outcome:
        """Trade all signals. If money ran short, chance decided who was served first, so the average over several fixed orders of
        service counts."""
        costs, limits = costs or self.costs(kind), limits or self.limits
        results = []
        for k in range(orders or self.plan.account.service_orders):
            r = run(
                self.t, signals, costs, self.charges, limits, self.flat_bar, self.plan.seed + k, target_first=kind == FAVOURABLE
            )
            results.append(r)
            if not r.short_of_money:
                break
        n, days = len(results), len(self.t.days)
        books = [Book.of(r.trades) for r in results]
        nets = np.stack([b.per_day(b.net, days) for b in books])[:, self.start :] / self.capital
        value = np.mean([b.per_day(b.value, days) for b in books], axis=0)[self.start :] / self.capital
        reasons = {w for r in results for w in r.refused}
        return Outcome(
            nets.mean(axis=0), value, nets, tuple(replace(b, day=b.day - self.start) for b in books),
            {w: sum(r.refused.get(w, 0) for r in results) / n for w in sorted(reasons)},
            max(r.most_used for r in results) / self.capital, sum(r.stopped_days for r in results) / n,
        )  # fmt: skip


__all__ = ["DOUBLE", "FAVOURABLE", "NORMAL", "Bench", "Outcome", "limits_of"]
