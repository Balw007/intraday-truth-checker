"""What if things were worse than the record? One rule with one setting, on the same days, with one thing changed at a time.

None of these is a forecast. They show how much air there is between a rule and a loss. Only twice the slippage and one very bad day
a year decide anything, and that is done with the walk-forward quarters in the verdict.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import numpy as np

from truthchecker.data.raw import Floats
from truthchecker.evidence.metrics import YEAR
from truthchecker.evidence.paths import falls, losing_streak, year_orders
from truthchecker.research.bench import Bench, Outcome
from truthchecker.research.thresholds import Thresholds
from truthchecker.trading.engine import Signals

MISSED, DRAWS = 0.25, 5


def what_if(bench: Bench, s: Signals, th: Thresholds) -> list[dict[str, Any]]:
    """Every line with the result a year as a part of the capital, and per trade in bps of its value."""
    seed, costs = bench.plan.seed, bench.costs()

    def go(name: str, shows: str, signals: Signals = s, **changed: Any) -> dict[str, Any]:
        r = bench.trade(signals, costs=replace(costs, **changed) if changed else None, orders=1)
        return row(name, shows, r)

    def row(name: str, shows: str, r: Outcome, extra: float = 0.0) -> dict[str, Any]:
        b = r.books[0]
        net = float(b.net.sum()) - extra * float(b.fees.sum())
        value = float(b.value.sum())
        return {"name": name, "shows": shows, "trades": len(b), "a_year": net / bench.capital / len(r.net) * YEAR,
                "bps": net / value * 1e4 if value else None}  # fmt: skip

    base = bench.trade(s, orders=1)
    out = [row("As measured", "Costs as measured in the prices, charges of the day.", base)]
    for k in (1.5, 2.0, 3.0):
        c = costs.times(k)
        out.append(go(f"{k:g} times the slippage", "Wider spreads, slower orders.", enter=c.enter, leave=c.leave, stop=c.stop))
    for k in (0.25, 0.5):
        out.append(row(f"Charges {k:.0%} higher", "A dearer broker or a higher tax. The trades stay the same.", base, k))
    out.append(
        go(
            "A tenth of the trading in every stock",
            "Orders shrink where they would be more than 1% of what is traded.",
            room=costs.room / 10,
        )
    )
    out.append(go("Stops fill three times as badly", "Falls that jump over the stop.", stop=costs.stop * 3,
                  stop_share_to_extreme=min(1.0, 3 * costs.stop_share_to_extreme)))  # fmt: skip
    later = s.take(np.flatnonzero(s.bar < 74))
    out.append(go("Every order five minutes later", "A slow computer or a slow decision. A rule that needs the first minute falls apart.",
                  replace(later, bar=later.bar + 1)))  # fmt: skip
    rng, missed = np.random.default_rng(seed), []
    for _ in range(DRAWS):
        missed.append(go("", "", s.take(np.flatnonzero(rng.random(len(s)) >= MISSED))))
    worst = min(missed, key=lambda r: r["a_year"])
    out.append(
        {
            **worst,
            "name": "One signal in four is missed",
            "shows": f"Computer off, line down. Worst of {DRAWS} random selections.",
        }
    )
    g = th.gap
    lost = g.loss_pct / 100 / g.once_in_days * float(base.value.sum())
    r = row("One very bad day a year", f"Everything bought or sold short on that day loses {g.loss_pct:g}%.", base)
    a_year = r["a_year"] - lost / len(base.net) * YEAR
    out.append(
        {
            **r,
            "a_year": a_year,
            "bps": a_year * len(base.net) / YEAR / float(base.value.sum()) * 1e4 if base.value.sum() else None,
        }
    )
    return out


def years(x: Floats, th: Thresholds) -> dict[str, Any]:
    """Years put together from blocks of days that really happened. The same days in another order, nothing worse."""
    orders = year_orders(len(x), th.test.block_days, th.drawdown.year_blocks, min(th.drawdown.paths, 2000), th.test.seed)
    total = x[orders].sum(axis=1)
    deep = falls(x, orders)
    runs = np.array([losing_streak(x[o]) for o in orders[:500]])
    q = (0.05, 0.25, 0.5, 0.75, 0.95)
    return {
        "result": {f"{k:g}": float(np.quantile(total, k)) for k in q}, "loses": float((total < 0).mean()),
        "largest_fall": {f"{k:g}": float(np.quantile(deep, k)) for k in q},
        "losing_days_in_a_row": {f"{k:g}": float(np.quantile(runs, k)) for k in q},
        "shows": "What the same days in another order would have done to the account in one year.",
        "does_not_show": "Days worse than any in the record, or a market that has changed.",
    }  # fmt: skip


__all__ = ["what_if", "years"]
