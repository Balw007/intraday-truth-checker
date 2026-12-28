"""The measures shown for a rule, each with its exact definition. None of them decides anything alone.

Units: x = the account's profit per day divided by its capital, one number for every session, zero without a trade. The account
starts every day with the same capital, so results add up and are not compounded. A year has 250 sessions.

    return a year           250 x mean(x)
    Sharpe ratio            sqrt(250) x mean(x) / sd(x), sd with n-1, no interest taken off (an account that is flat every
                            night could earn it elsewhere)
    Sharpe, allowing for
    days that hang together mean(x) / sd(x) x Lo's factor q / sqrt(q + 2 sum (q-k) r^k), q = 250, r = correlation of a day with
                            the next (Lo 2002)
    Sortino ratio           sqrt(250) x mean(x) / sqrt(mean(min(x, 0)^2))
    largest fall            greatest distance of the running total below its highest point so far, the start included
    Calmar ratio            return a year / largest fall
    win rate                trades with a profit after costs / all trades
    profit factor           sum of winning trades / -sum of losing trades, after costs
    expectancy              mean result of a trade after costs, in rupees and in hundredths of a percent (bps) of its value
    exposure                time average of the money in the market / capital, over all minutes from 09:15 to 15:30
    turnover                rupees bought or sold short per day / capital, one way
    costs to gross profit   (slippage + charges) / result before costs, only if that is a profit
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from truthchecker.core.errors import InvalidRun
from truthchecker.data.raw import Floats
from truthchecker.evidence.paths import losing_streak, worst_fall

YEAR = 250


@dataclass(frozen=True)
class TradeColumns:
    """What the measures need to know about single trades, in rupees."""

    net: Floats
    value: Floats
    before_costs: Floats
    slippage: Floats
    fees: Floats
    minutes: Floats


Measures = dict[str, float | int | None]


def _ratio(a: float, b: float) -> float | None:
    return a / b if b > 0 and math.isfinite(a) else None


def lo_factor(r: float, q: int = YEAR) -> float:
    """What a daily Sharpe ratio is multiplied with to get that of q days, if neighbouring days correlate with r."""
    k = np.arange(1, q)
    under = q + 2 * float(((q - k) * r**k).sum())
    return q / math.sqrt(under) if under > 0 else math.nan


def of_days(x: Floats) -> Measures:
    """Measures that only need the daily results."""
    if not len(x) or not np.isfinite(x).all():
        raise InvalidRun("measures need a finite result for every day")
    mean, sd = float(x.mean()), float(x.std(ddof=1)) if len(x) > 1 else 0.0
    fall = worst_fall(x)
    below = math.sqrt(float((np.minimum(x, 0) ** 2).mean()))
    r = float(np.corrcoef(x[:-1], x[1:])[0, 1]) if len(x) > 3 and x[:-1].std() > 0 and x[1:].std() > 0 else 0.0
    sharpe = _ratio(mean, sd)
    return {
        "days": len(x),
        "total": float(x.sum()),
        "a_year": YEAR * mean,
        "sharpe": None if sharpe is None else sharpe * math.sqrt(YEAR),
        "sharpe_linked_days": None if sharpe is None else sharpe * lo_factor(r),
        "next_day_correlation": r,
        "sortino": None if below == 0 else mean / below * math.sqrt(YEAR),
        "largest_fall": fall,
        "calmar": _ratio(YEAR * mean, fall),
        "best_day": float(x.max()),
        "worst_day": float(x.min()),
        "days_with_profit": float((x > 0).mean()),
        "losing_days_in_a_row": losing_streak(x),
    }


def of_trades(t: TradeColumns, days: int, capital: float) -> Measures:
    n = len(t.net)
    if not n:
        return {"trades": 0}
    if not all(np.isfinite(getattr(t, k)).all() for k in ("net", "value", "before_costs", "slippage", "fees")):
        raise InvalidRun("a trade has a result that is not a number")
    won, lost = t.net[t.net > 0], t.net[t.net <= 0]
    before, cost = float(t.before_costs.sum()), float(t.slippage.sum() + t.fees.sum())
    traded = float(t.value.sum())
    return {
        "trades": n,
        "trades_a_day": n / days,
        "win_rate": len(won) / n,
        "average_win": float(won.mean()) if len(won) else None,
        "average_loss": float(lost.mean()) if len(lost) else None,
        "profit_factor": _ratio(float(won.sum()), -float(lost.sum())),
        "expectancy": float(t.net.mean()),
        "expectancy_bps": float(t.net.sum()) / traded * 1e4,
        "before_costs_bps": before / traded * 1e4,
        "slippage_bps": float(t.slippage.sum()) / traded * 1e4,
        "charges_bps": float(t.fees.sum()) / traded * 1e4,
        "net": float(t.net.sum()),
        "before_costs": before,
        "slippage": float(t.slippage.sum()),
        "charges": float(t.fees.sum()),
        "costs_to_gross_profit": cost / before if before > 0 else None,
        "turnover": traded / days / capital,
        "minutes_held": float(t.minutes.mean()),
        "losing_trades_in_a_row": losing_streak(t.net),
        "best_trade": float(t.net.max()),
        "worst_trade": float(t.net.min()),
    }


def exposure(held: Floats, capital: float) -> float:
    """`held`: rupees in the market in every bar (day x bar)."""
    return float(held.mean() / capital)


__all__ = ["YEAR", "Measures", "TradeColumns", "exposure", "lo_factor", "of_days", "of_trades"]
