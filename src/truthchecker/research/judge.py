"""From evidence to a verdict. Numbers in, words out: this module sees no prices, no strategy and no settings of one.

Order of the questions
    1. Is something missing or not a number?                      no verdict at all
    2. Is every setting surely below the smallest useful edge?    REJECTED
    3. Is a check of the development days not passed?             INCONCLUSIVE, with the checks named
    4. Is something about data, costs or broker not confirmed?    INCONCLUSIVE
    5. No unseen days yet?                                        INCONCLUSIVE, stage "candidate"
    6. Did the unseen days confirm it?                            WORTH PAPER TRADING, REJECTED or INCONCLUSIVE
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

from truthchecker.core.errors import InvalidRun
from truthchecker.research.thresholds import Thresholds

REJECTED, INCONCLUSIVE, WORTH = "REJECTED", "INCONCLUSIVE", "WORTH PAPER TRADING"


@dataclass(frozen=True)
class Setting:
    """One setting on all development days. Results per session as a part of the capital."""

    id: str
    upper: float  # the true mean is below this with 97.5% certainty
    needed: float  # mean that the smallest useful edge would give with this much trading
    usable: bool  # enough days with trades to say anything
    cheap_upper: float | None = None  # the same at favourable costs, worked out only if it matters
    cheap_needed: float | None = None


@dataclass(frozen=True)
class Evidence:
    """All of `walk_...` is about the joined quarters of the walk-forward choice."""

    settings: tuple[Setting, ...]
    chosen: bool  # some setting had a profit on all development days
    active_days: int  # days with trades of the best setting
    enough: bool
    luck: float  # chance of the final setting's result by luck, allowing for everything tried
    tried: int
    walk_luck: float
    walk_mean: float
    walk_active_days: int
    walk_enough: bool
    stress_mean: float
    without_best_days: float  # sum
    left_without_best_stock: float  # part of the profit
    without_best_year: float  # sum
    after_gap: float  # mean
    fall: float  # part of the capital
    months: float
    control_luck: float
    worst_order_mean: float


@dataclass(frozen=True)
class Check:
    id: str
    title: str
    passed: bool
    found: str
    needed: str
    why: str


@dataclass(frozen=True)
class Unseen:
    """Result of the one test on days nobody had looked at."""

    luck: float
    passes: bool  # after sharing the 5% among the rules opened together
    upper: float
    needed: float
    stress_mean: float  # walk-forward and unseen days together, at the dearer slippage


@dataclass(frozen=True)
class Judgement:
    verdict: str
    stage: str
    summary: str
    checks: tuple[Check, ...]
    open_points: tuple[str, ...]
    next: tuple[str, ...]
    reasons: tuple[str, ...] = field(default=())

    def plain(self) -> dict[str, Any]:
        return asdict(self)


def _pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}%"


def _year(x: float) -> str:
    """An average day as a year of 250 sessions."""
    return f"{100 * 250 * x:+.1f}% a year"


def checks(e: Evidence, th: Thresholds) -> tuple[Check, ...]:
    level, best = th.test.level, f"{th.without_best_days_pct:g}%"
    return (
        Check("sample", "Enough days with trades", e.enough, f"{e.active_days} days",
              f"{th.sample.active_days} days, in at least {_pct(th.sample.active_blocks_share, 0)} of the ten-day blocks",
              "With fewer, a few lucky days decide everything."),
        Check("chosen", "A setting that made money", e.chosen, "yes" if e.chosen else "none", "at least one",
              "If no setting had a profit on the development days, there is nothing to go on with."),
        Check("luck", "Better than luck, allowing for everything tried", e.luck <= level, _pct(e.luck), f"at most {_pct(level, 0)}",
              f"Chance that the best of {e.tried} worthless tries looks as good as this setting."),
        Check("walk", "Works on the next quarter, not only in hindsight", e.walk_luck <= level and e.walk_mean > 0 and e.walk_enough,
              f"{_pct(e.walk_luck)}, {_year(e.walk_mean)}, {e.walk_active_days} days with trades",
              f"at most {_pct(level, 0)}, with at least {th.sample.active_days} days",
              "Settings chosen on the past only, then traded for the following quarter, twelve times."),
        Check("stress", f"Still positive at {th.stress_slippage:g} times the slippage", e.stress_mean > 0, _year(e.stress_mean), "above 0",
              "Real fills may be worse than the measured ones."),
        Check("best days", f"Still positive without the best {best} of days", e.without_best_days > 0, _pct(e.without_best_days),
              "above 0%", "A rule that lives from a handful of days may never see such days again."),
        Check("best stock", "Does not depend on one stock", e.left_without_best_stock >= th.without_best_stock_left,
              f"{_pct(e.left_without_best_stock, 0)} of the profit left", f"at least {_pct(th.without_best_stock_left, 0)}",
              "What works in one stock only is probably that stock's history."),
        Check("best year", "Still positive without its best year", e.without_best_year > 0, _pct(e.without_best_year), "above 0%",
              "What works in one kind of market only stops when the market changes."),
        Check("gap", f"Survives one very bad day in {th.gap.once_in_days}", e.after_gap > 0, _year(e.after_gap), "above 0",
              f"A day on which everything bought or sold short loses {th.gap.loss_pct:g}%. The record may simply not contain one yet."),
        Check("fall", "Bearable falls", e.fall <= th.drawdown.most_pct / 100, _pct(e.fall), f"at most {th.drawdown.most_pct:g}%",
              f"Largest fall within a year that {_pct(th.drawdown.quantile, 0)} of re-ordered years stay below."),
        Check("months", "Positive in half of the months", e.months >= th.months_positive, _pct(e.months, 0),
              f"at least {_pct(th.months_positive, 0)}", "Long losing stretches are hard to sit through."),
        Check("control", "Better than holding the same stocks at the same times", e.control_luck <= level, _pct(e.control_luck),
              f"at most {_pct(level, 0)}", "Otherwise the profit is the drift of the stocks, not the rule."),
        Check("order", "Does not depend on who is served first", e.worst_order_mean > 0, _year(e.worst_order_mean), "above 0",
              "When money is short, chance decides which signals are traded. The least lucky order must still make money."),
    )  # fmt: skip


def _finite(e: Evidence, u: Sequence[float | None]) -> None:
    values: list[tuple[str, float | None]] = [(k, v) for k, v in vars(e).items() if isinstance(v, float)]
    values += [(f"setting {s.id}", x) for s in e.settings for x in (s.upper, s.needed)]
    values += [("a result on unseen days", x) for x in u]
    bad = sorted({k for k, v in values if v is None or not math.isfinite(v)})
    if bad:
        raise InvalidRun(f"no verdict: {', '.join(bad)} could not be worked out")
    if not e.settings:
        raise InvalidRun("no verdict: there is no setting to judge")
    for name in ("luck", "walk_luck", "control_luck"):
        if not 0 < getattr(e, name) <= 1:
            raise InvalidRun(f"no verdict: {name} is not a probability")


def hopeless(e: Evidence) -> bool:
    """Every setting surely stays below the smallest useful edge, even if orders cost less than we think."""
    return all(
        s.usable
        and s.upper < s.needed
        and s.cheap_upper is not None
        and s.cheap_needed is not None
        and s.cheap_upper < s.cheap_needed
        for s in e.settings
    )


def judge(
    e: Evidence, open_points: Sequence[str], th: Thresholds, unseen: Unseen | None = None, where: str = "2026"
) -> Judgement:
    _finite(e, () if unseen is None else (unseen.luck, unseen.upper, unseen.needed, unseen.stress_mean))
    done = checks(e, th)
    failed = [c for c in done if not c.passed]
    points, edge = tuple(open_points), f"{th.smallest_edge_bps:g} hundredths of a percent per trade"

    def end(verdict: str, stage: str, summary: str, *following: str) -> Judgement:
        return Judgement(
            verdict, stage, summary, done, points, following, tuple(f"{c.title}: {c.found}, needed {c.needed}" for c in failed)
        )

    if hopeless(e):
        return end(REJECTED, "development",
                   f"No setting reaches a useful profit. Even the upper end of what the data allow is below {edge}, also when orders "
                   "are cheaper than assumed.",
                   "Do not trade this. Do not search for other settings of it either: every further try makes a lucky result more likely.")  # fmt: skip
    if failed:
        names = ", ".join(c.title.lower() for c in failed)
        return end(INCONCLUSIVE, "development", f"Not shown to work. {len(failed)} of {len(done)} checks not passed: {names}.",
                   "Treat it as not working. If you have a reason to believe in it, let it run on pretend money and look at future days.")  # fmt: skip
    if points:
        return end(INCONCLUSIVE, "candidate", "Every check on past days is passed, but something the result rests on is not confirmed.",
                   *(f"Settle this: {p}." for p in points))  # fmt: skip
    if unseen is None:
        return end(INCONCLUSIVE, "candidate", "Passed every check on the development days. Still to prove itself on days nobody has looked at.",
                   f"Name it for the one opening of {where}, or plan a forward test.")  # fmt: skip
    if unseen.passes and unseen.stress_mean > 0:
        return end(WORTH, "confirmed", f"Passed every check on past days and repeated itself on unseen days ({_pct(unseen.luck)} chance of that "
                   "by luck). This is no promise of profit.",
                   "Trade it with pretend money for 250 sessions before thinking about real money.")  # fmt: skip
    if unseen.upper < unseen.needed:
        return end(REJECTED, "closed", f"It did not repeat itself on unseen days: even the upper end there is below {edge}.",
                   "Do not trade this.")  # fmt: skip
    return end(INCONCLUSIVE, "closed", f"The unseen days neither confirm nor refute it ({_pct(unseen.luck)} chance of this result by luck).",
               "These days are used up now. Only a forward test can still decide.")  # fmt: skip


def as_it_stands(told: Mapping[str, Any], points: Sequence[str]) -> dict[str, Any]:
    """A verdict from unseen days, as it stands today. It is final, but not a good one while something it rests on is unconfirmed."""
    if told["verdict"] != WORTH or not points:
        return dict(told)
    return {
        **told, "verdict": INCONCLUSIVE, "open_points": list(points), "next": [f"Settle this: {p}." for p in points],
        "summary": "It repeated itself on unseen days, but something the result rests on is not confirmed any more.",
    }  # fmt: skip


__all__ = [
    "INCONCLUSIVE",
    "REJECTED",
    "WORTH",
    "Check",
    "Evidence",
    "Judgement",
    "Setting",
    "Unseen",
    "as_it_stands",
    "checks",
    "hopeless",
    "judge",
]
