"""The program checks itself on invented markets in which the truth is known.

Every case says beforehand what must come out. Ten cases are ordinary worlds, twelve are strategies built to fool a tester. They
run through the same code as real experiments, on a record of their own that is thrown away. A case that fails means that verdicts
of this version cannot be trusted.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from truthchecker.core.errors import HoldoutLocked, InvalidRun, RuleError
from truthchecker.core.sessions import SLOTS, load_calendar
from truthchecker.data.checks import first_fault
from truthchecker.data.dataset import Dataset, Gate, Locked, Plan, load_plan
from truthchecker.data.markets import Planted, invent
from truthchecker.data.raw import Bools, Floats
from truthchecker.data.tables import Tables
from truthchecker.evidence.blocks import blocks
from truthchecker.research.bench import Bench, conditions
from truthchecker.research.experiment import Experiment, Now, look_at_kinds
from truthchecker.research.holdout import open_holdout
from truthchecker.research.leak import check_no_look_ahead
from truthchecker.research.regimes import load_kinds
from truthchecker.research.registry import Registry
from truthchecker.research.thresholds import Thresholds, load_thresholds
from truthchecker.rules.language import Names, check, parse
from truthchecker.rules.series import FIELDS, FUNCTIONS, PRICE_FIELDS
from truthchecker.rules.spec import Strategy
from truthchecker.trading.charges import Charges, load_charges
from truthchecker.trading.engine import NEVER, Signals
from truthchecker.trading.fills import FillSettings, load_fills

TODAY = date(2026, 12, 28)
MANY, FITTED, LUCKY = 109, 116, 112  # invented markets in which the trap is baited: chance alone looks convincing there
MANIFEST = {"coverage": {"share": 1.0}, "stock_list_status": "VERIFIED", "problems": []}


@dataclass(frozen=True)
class Found:
    passed: bool
    text: str


class Lab:
    """Invented markets, and experiments on them."""

    def __init__(self, config: Path, folder: Path):
        self.config, self.folder = config, folder
        self.plan: Plan = load_plan(config / "research.yaml")
        th = load_thresholds(config / "verdict.yaml")
        self.th: Thresholds = replace(th, test=replace(th.test, draws=1999), drawdown=replace(th.drawdown, paths=1000))
        cal = load_calendar(config / "calendar.yaml")
        self.years = tuple(cal.full_days(self.plan.development[0], self.plan.development[1]))
        self.whole = tuple(cal.full_days(self.plan.development[0], self.plan.holdout[1]))
        self.charges = load_charges(config, "zerodha")
        self._n = 0

    def fills(self, spread_ticks: float | None = None) -> FillSettings:
        """Invented prices have hardly any spread. `spread_ticks` sets half of it; zero takes every cost of an order away."""
        f = load_fills(self.config / "fills.yaml")
        if spread_ticks is None:
            return f
        if spread_ticks == 0:
            return replace(
                f, floor_ticks=0.0, wild_constant=0.0, wild_slope=0.0, impact=0.0, delay_share=0.0, stop_share_to_extreme=0.0
            )
        return replace(f, floor_ticks=spread_ticks)

    def bench(self, t: Tables, charges: Charges | None = None, fills: FillSettings | None = None) -> Bench:
        return Bench(Dataset("Dinvented", MANIFEST, t, self.plan), charges or self.charges, fills or self.fills())

    def experiment(
        self, t: Tables, s: Strategy, charges: Charges | None = None, fills: FillSettings | None = None
    ) -> tuple[Experiment, dict[str, Any]]:
        self._n += 1
        registry = Registry(self.folder / f"case{self._n}.db", demo=True)
        x = Experiment(s, self.bench(t, charges, fills), registry, self.th, self.folder / f"case{self._n}")
        return x, x.run(TODAY)

    def with_rates(self, factor: float) -> Charges:
        """All taxes and fees multiplied. Zero gives a world without charges, in which worthless rules neither win nor lose."""
        rates = {
            n: tuple(replace(e, value=str(round(float(e.value) * factor, 9))) if n != "gst_on_sebi_fee" else e for e in es)
            for n, es in self.charges.rates.items()
        }
        p = self.charges.plan
        plan = replace(
            p, flat=str(float(p.flat) * factor), pct=str(round(float(p.pct) * factor, 9)), min=str(float(p.min) * factor)
        )
        return Charges(rates, self.charges.plans, self.charges.broker, plan)


def breakout(reward: str = "[1, 2]") -> Strategy:
    text = (Path(__file__).parents[1] / "rules" / "shipped" / "opening_breakout.yaml").read_text(encoding="utf-8")
    return Strategy(text.replace("try: [1, 2]", f"try: {reward}") if reward else text.replace("try: [1, 2], ", ""))


def rule(entry: str, exits: str, params: str = "", let: str = "") -> Strategy:
    return Strategy(f"""
schema: 1
id: selfcheck
version: 1
title: A rule of the self-check
family: selfcheck
kind: other
about: Only for invented prices.
params: {{{params}}}
let: {{{let}}}
entry: {{{entry}}}
exit: {{{exits}}}
""")


def failed(body: dict[str, Any]) -> list[str]:
    return [c["id"] for c in body["judgement"]["checks"] if not c["passed"]]


def _told(body: dict[str, Any]) -> str:
    j, t = body["judgement"], body["in_hindsight"]["trades"]
    bps = t.get("expectancy_bps")
    text = f"{j['verdict']} ({j['stage']}), {t['trades']:.0f} trades"
    text += "" if bps is None else f", {bps:+.1f} bps each after costs, {t['before_costs_bps']:+.1f} before"
    return text + (f". Not passed: {', '.join(failed(body))}" if failed(body) else "")


def _candidate(body: dict[str, Any]) -> bool:
    return bool(body["judgement"]["stage"] == "candidate")


def _stopped_by(body: dict[str, Any], *ids: str) -> Found:
    return Found(not _candidate(body) and all(i in failed(body) for i in ids), _told(body))


# --- ten worlds ------------------------------------------------------------------------------------------------------


def random_walk(lab: Lab) -> Found:
    _, b = lab.experiment(invent(lab.years, 10, 101), breakout())
    before = b["in_hindsight"]["trades"]["before_costs_bps"]
    return Found(not _candidate(b) and "luck" in failed(b) and abs(before) < 3, _told(b))


def clear_edge(lab: Lab) -> Found:
    _, b = lab.experiment(invent(lab.years, 10, 102, planted=Planted(35)), breakout())
    return Found(_candidate(b) and not failed(b), _told(b))


def weak_edge(lab: Lab) -> Found:
    _, b = lab.experiment(invent(lab.years, 10, 103, planted=Planted(16)), breakout())
    return Found(not _candidate(b) and b["in_hindsight"]["trades"]["before_costs_bps"] > 5, _told(b))


def edge_on_wild_days(lab: Lab) -> Found:
    def wild(lively: Floats, days: tuple[date, ...]) -> Bools:
        return np.asarray(lively > np.median(lively))

    x, _b = lab.experiment(invent(lab.years, 10, 104, planted=Planted(80, where=wild)), breakout())
    rows = look_at_kinds(x, load_kinds(lab.config / "regimes.yaml"))["kinds"]
    kinds = {r["kind"]: r for r in rows if r["question"] == "How much prices moved lately"}
    apart = min(r["differs"] for r in kinds.values() if r["differs"] is not None)
    text = f"wild days {kinds['wild']['bps']:+.1f} bps a trade, calm days {kinds['calm']['bps']:+.1f}; chance of that by luck {apart:.1%}"
    return Found(apart <= 0.05 and kinds["wild"]["bps"] > kinds["calm"]["bps"], text)


def edge_that_ended(lab: Lab) -> Found:
    def early(lively: Floats, days: tuple[date, ...]) -> Bools:
        return np.array([d.year < 2024 for d in days])

    _, b = lab.experiment(invent(lab.years, 10, 105, planted=Planted(40, where=early)), breakout())
    return _stopped_by(b, "best year")


def dear_orders(lab: Lab) -> Found:
    t = invent(lab.years, 10, 106, planted=Planted(35))
    (_, cheap), (_, dear) = lab.experiment(t, breakout()), lab.experiment(t, breakout(), lab.with_rates(4))
    return Found(
        _candidate(cheap) and not _candidate(dear), f"usual charges: {_told(cheap)}; four times the charges: {_told(dear)}"
    )


def dear_fills(lab: Lab) -> Found:
    """Low charges and wide spreads. Everything is fine as measured, and gone when orders cost twice the slippage."""
    _, b = lab.experiment(invent(lab.years, 10, 107, planted=Planted(17)), breakout(""), lab.with_rates(0.1), lab.fills(5))
    normal, double = (next(r["bps"] for r in b["what_if"] if r["name"] == n) for n in ("As measured", "2 times the slippage"))
    ok = normal > 0 > double and failed(b) == ["stress"]
    return Found(ok, f"{normal:+.1f} bps a trade as measured, {double:+.1f} at twice the slippage; {_told(b)}")


RARE = rule(
    'from: "10:30", until: "14:00", long: "close > prev(close, 6) * 1.013"',
    "stop_distance: close * 0.01, target_distance: close * 0.01",
)


def few_trades(lab: Lab) -> Found:
    _, b = lab.experiment(invent(lab.years, 5, 108), RARE)
    ok = "sample" in failed(b) and b["judgement"]["verdict"] == "INCONCLUSIVE" and 0 < b["evidence"]["active_days"] < 100
    return Found(ok, f"{b['evidence']['active_days']} days with trades; {_told(b)}")


NARROW = rule(
    'from: "10:00", until: "13:00", long: "close > opening_high(3) and prev(close, 1) <= opening_high(3)", '
    'short: "close < opening_low(3) and prev(close, 1) >= opening_low(3)"',
    "hold: 6, stop_distance: close * 0.01",
)


def thin_margin(lab: Lab) -> Found:
    """Seven thousand trades with a small profit each. Orders that fill half as badly again as measured take all of it."""
    _, b = lab.experiment(invent(lab.years, 10, 117, planted=Planted(25)), NARROW, lab.with_rates(0.1), lab.fills(3))
    normal, worse = (next(r["bps"] for r in b["what_if"] if r["name"] == n) for n in ("As measured", "1.5 times the slippage"))
    ok = normal > 0 > worse and "stress" in failed(b) and not _candidate(b)
    return Found(ok, f"{normal:+.1f} bps a trade as measured, {worse:+.1f} at 1.5 times the slippage; {_told(b)}")


def too_few(lab: Lab) -> Found:
    """A rule that waits for large gaps and then earns a great deal, a few dozen times in four years."""
    text = breakout("").text.replace("usable and close", "wide and usable and close")
    text = text.replace("  usable: ", "  wide: abs(day_open / before - 1) * 100 > 1.5\n  usable: ")
    _, b = lab.experiment(invent(lab.years, 5, 118, planted=Planted(60)), Strategy(text))
    t = b["in_hindsight"]["trades"]
    ok = t["expectancy_bps"] > 20 and "sample" in failed(b) and b["judgement"]["verdict"] == "INCONCLUSIVE"
    return Found(ok, f"{b['evidence']['active_days']} days with trades; {_told(b)}")


SEARCH = rule(
    'from: "10:00", until: "13:00", long: "close > average(close, bars) * (1 + far / 1000)", '
    'short: "close < average(close, bars) * (1 - far / 1000)"',
    "stop_distance: close * 0.006, target_distance: close * 0.006 * reward",
    "bars: {value: 6, min: 2, max: 20, try: [3, 6, 9]}, far: {value: 1, min: 0, max: 9, try: [0.5, 1, 1.5, 2, 2.5]}, "
    "reward: {value: 1, min: 0.5, max: 4, try: [1, 2]}",
)


def many_tries(lab: Lab) -> Found:
    """Without any costs thirty worthless settings are as often up as down. The best of them looks good and must not count."""
    _, b = lab.experiment(invent(lab.years, 10, MANY), SEARCH, lab.with_rates(0), lab.fills(0))
    luck = b["final"]["luck"]
    ok = not _candidate(b) and luck["alone"] <= 0.05 < luck["corrected"]
    text = f"best of 30: chance by luck {luck['alone']:.1%} if it were the only one, {luck['corrected']:.1%} allowing for all"
    return Found(ok, f"{text}; {_told(b)}")


LONG_ALL = rule('from: "10:00", until: "10:00", long: close > 0', "hold: 60")


def stocks_that_move_together(lab: Lab) -> Found:
    """Ten positions that rise and fall together are one observation, not ten."""
    x, b = lab.experiment(invent(lab.years, 10, 110, shared=0.95), LONG_ALL)
    book = x.outcome(0).books[0]
    share = book.net / book.value
    naive = float(share.std(ddof=1) / np.sqrt(len(share)))
    r = x.outcome(0)
    real = float(blocks(r.net / r.value.mean(), 10).error[0])
    return Found(
        real > 2 * naive,
        f"error of the mean {1e4 * real:.1f} bps by days, {1e4 * naive:.1f} bps if every trade counted; {_told(b)}",
    )


# --- twelve strategies built to fool a tester -------------------------------------------------------------------------


def looks_ahead(lab: Lab) -> Found:
    names, refused = Names(FIELDS, PRICE_FIELDS, FUNCTIONS, {}, {}), 0
    tries = ("prev(close, -1)", "prev(close, 0)", "close[1]", "future(close, 1)", "tomorrow_open", "day_close")
    for text in tries:
        try:
            check(parse(text, "x"), names, "x")
        except RuleError:
            refused += 1
    t = invent(lab.years[:200], 5, 111)

    def cheat(x: Tables) -> Signals:  # buys at 10:00 what stands higher at 15:00
        up = np.nan_to_num(x.close[:, :, 68], nan=0.0) > x.close[:, :, 8]
        stock, day = np.nonzero(up.T)[::-1]
        n = len(stock)
        price, none = x.close[stock, day, 8], np.full(n, np.nan)
        return Signals(
            stock, day, np.full(n, 8), np.ones(n, int), price, none, none, np.full(n, NEVER), np.full(n, NEVER), np.zeros(n)
        )

    try:
        check_no_look_ahead(cheat, t, 30, 1)
        caught = False
    except InvalidRun:
        caught = True
    return Found(
        refused == len(tries) and caught,
        f"{refused} of {len(tries)} ways to write it are refused; a program that cheats is {'caught' if caught else 'NOT caught'}",
    )


def one_lucky_trade(lab: Lab) -> Found:
    """A rule without an edge, and one day on which one of its stocks climbs by 60%."""
    t = invent(lab.years, 5, LUCKY)
    px = {k: getattr(t, k).copy() for k in ("open", "high", "low", "close")}
    for x in px.values():
        x[0, 700, 9:] *= 1 + 0.6 * np.arange(1, SLOTS - 8) / (SLOTS - 9)
        x[0, 701:] *= 1.6
    before = t.before.copy()
    before[0, 701:] *= 1.6
    late = t.late and replace(t.late, open=px["open"], high=px["high"], low=px["low"])
    only = rule('from: "10:00", until: "10:00", long: "close > prev(close, 2)"', "hold: 60")
    _, b = lab.experiment(replace(t, **px, before=before, late=late), only, lab.with_rates(0), lab.fills(0))
    d = b["in_hindsight"]["days"]
    ok = not _candidate(b) and d["total"] > 0 > d["total"] - d["best_day"] and "best days" in failed(b)
    return Found(ok, f"best day {d['best_day']:+.1%} of the capital, all days together {d['total']:+.1%}; {_told(b)}")


def eaten_by_costs(lab: Lab) -> Found:
    _, b = lab.experiment(invent(lab.years, 10, 113, planted=Planted(12)), breakout(""))
    t = b["in_hindsight"]["trades"]
    return Found(t["before_costs_bps"] > 2 and t["expectancy_bps"] < 0 and b["judgement"]["verdict"] == "REJECTED", _told(b))


def one_stock(lab: Lab) -> Found:
    def third(lively: Floats, days: tuple[date, ...]) -> Bools:
        on = np.zeros((10, len(days)), bool)
        on[3] = True
        return on

    _, b = lab.experiment(invent(lab.years, 10, 114, planted=Planted(170, where=third)), breakout(), lab.with_rates(0.1))
    return Found(failed(b) == ["best stock"], _told(b))


def one_kind_of_market(lab: Lab) -> Found:
    def only_2024(lively: Floats, days: tuple[date, ...]) -> Bools:
        return np.array([d.year == 2024 for d in days])

    _, b = lab.experiment(invent(lab.years, 10, 115, planted=Planted(70, where=only_2024)), breakout(), lab.with_rates(0.1))
    return Found("best year" in failed(b) and "luck" not in failed(b) and not _candidate(b), _told(b))


def fitted(lab: Lab) -> Found:
    """The best of thirty settings on noise without costs: good in hindsight, nothing on the following quarters."""
    _, b = lab.experiment(invent(lab.years, 10, FITTED), SEARCH, lab.with_rates(0), lab.fills(0))
    best, walk = b["in_hindsight"]["days"]["sharpe"], b["measures"]["days"]["sharpe"]
    ok = not _candidate(b) and "walk" in failed(b) and best > 0.7 and walk < best / 1.5
    return Found(ok, f"Sharpe ratio {best:.2f} in hindsight, {walk:.2f} on the following quarters; {_told(b)}")


def survivors(lab: Lab) -> Found:
    """A list of companies that all did well. Buying at ten and selling at three earns their drift and knows nothing."""
    t = invent(lab.years, 10, 117, drift_bps_a_day=45, shared=0.2)
    _, b = lab.experiment(t, LONG_ALL)
    ok = not _candidate(b) and "control" in failed(b) and b["evidence"]["walk_luck"] <= 0.05
    return Found(
        ok,
        f"it looks good by itself ({b['evidence']['walk_luck']:.1%} chance by luck), but not against the same stocks at the same times; {_told(b)}",
    )


def broken_feed(lab: Lab) -> Found:
    """A feed with wrong highs: half of them 6% too high, half 30%. A target 4% away would be reached by them all the time."""
    t = invent(lab.years, 10, 118)
    rng = np.random.default_rng(118)
    i, j = np.nonzero(rng.random(t.fault.shape) < 0.3)
    k = rng.integers(20, 60, len(i))
    high = t.high.copy()
    high[i, j, k] = np.maximum(t.open[i, j, k], t.close[i, j, k]) * np.where(np.arange(len(i)) % 2, 1.06, 1.30)
    bars = [{"open": t.open[s], "high": high[s], "low": t.low[s], "close": t.close[s], "volume": t.volume[s]} for s in range(10)]
    fault = np.stack([first_fault(x, t.trading) for x in bars])
    greedy = rule('from: "10:00", until: "10:00", long: close > 0', "target_distance: close * 0.04")
    _, naive = lab.experiment(replace(t, high=high), greedy, fills=replace(lab.fills(), lone_times=1e6))
    _, checked = lab.experiment(replace(t, high=high, fault=fault), greedy)
    a, c = (x["in_hindsight"]["trades"]["expectancy_bps"] for x in (naive, checked))
    ok = a > 30 and c < 0 and not _candidate(checked)
    return Found(ok, f"believed: {a:+.1f} bps a trade; with the checks: {c:+.1f}; {_told(checked)}")


class _Sets:
    def __init__(self, whole: Tables, plan: Plan):
        self.whole, self.plan = whole, plan

    def verify(self, dataset_id: str, needs: str = "development") -> None:
        """Nothing on a disk, nothing to check."""

    def load(self, dataset_id: str, period: str = "development", gate: Gate | None = None) -> Dataset:
        (gate or Locked()).admit(dataset_id)
        return Dataset(dataset_id, MANIFEST, self.whole, self.plan)


def second_look_at_the_holdout(lab: Lab) -> Found:
    whole = invent(lab.whole, 10, 119, planted=Planted(35))
    x, _b = lab.experiment(whole.span(0, len(lab.years)), breakout())
    sets, fills = _Sets(whole, lab.plan), load_fills(lab.config / "fills.yaml")
    now = Now(x.registry, lab.th, lab.charges, TODAY, conditions(x.bench.fills, x.bench.plan))
    first = open_holdout(now, [x.id], {x.id: x.strategy}, sets, fills)  # type: ignore[arg-type]
    other = Experiment(breakout("[1.2, 1.7]"), x.bench, x.registry, lab.th, x.results)
    other.run(TODAY)
    refused = 0
    for names in ([x.id], [other.id], [x.id, other.id]):
        try:
            both = {x.id: x.strategy, other.id: other.strategy}
            open_holdout(now, names, both, sets, fills)  # type: ignore[arg-type]
        except HoldoutLocked:
            refused += 1
    verdict = first["rules"][x.id]["judgement"]["verdict"]
    return Found(
        refused == 3 and len(x.registry.chain.rows("holdout opened")) == 1,
        f"first opening: {verdict}; {refused} of 3 further openings refused",
    )


def losses_that_come_together(lab: Lab) -> Found:
    """Small steady gains in ten stocks at once, and about twice a year a day on which all of them fall by 7%."""
    t = invent(lab.years, 10, 120, drift_bps_a_day=30, shared=0.3)
    rng = np.random.default_rng(120)
    px = {k: getattr(t, k).copy() for k in ("open", "high", "low", "close")}
    before = t.before.copy()
    down = np.ones(SLOTS)
    down[20:26] = 1 - 0.07 * np.arange(1, 7) / 6
    down[26:] = 0.93
    for d in rng.choice(np.arange(30, len(lab.years) - 1), 8, replace=False):
        for x in px.values():
            x[:, d] *= down
            x[:, d + 1 :] *= 0.93
        before[:, d + 1 :] *= 0.93
    late = t.late and replace(t.late, open=px["open"], high=px["high"], low=px["low"])
    _, b = lab.experiment(replace(t, **px, before=before, late=late), LONG_ALL)
    worst = b["in_hindsight"]["days"]["worst_day"]
    return Found(
        not _candidate(b) and worst < -0.015, f"worst day {worst:.1%} of the capital over all positions together; {_told(b)}"
    )


@dataclass(frozen=True)
class Case:
    id: str
    group: str
    title: str
    expected: str
    run: Callable[[Lab], Found]


WORLD, ATTACK = "Worlds with a known truth", "Strategies built to fool a tester"
CASES: tuple[Case, ...] = (
    Case("random_walk", WORLD, "Prices without any pattern", "Not a candidate, and close to zero before costs", random_walk),
    Case("clear_edge", WORLD, "A clear planted pattern", "Candidate with every check passed", clear_edge),
    Case("weak_edge", WORLD, "A planted pattern hardly larger than the costs", "Seen before costs, but not a candidate", weak_edge),
    Case("edge_on_wild_days", WORLD, "A pattern on lively days only", "The table by kind of day shows the difference", edge_on_wild_days),
    Case("edge_that_ended", WORLD, "A pattern that ended in 2023", "Not a candidate: nothing is left without its best year", edge_that_ended),
    Case("dear_orders", WORLD, "The clear pattern with four times the charges", "Candidate at usual charges, not at high ones", dear_orders),
    Case("dear_fills", WORLD, "A pattern that covers the usual slippage but not twice of it", "Stopped by the slippage check alone", dear_fills),
    Case("few_trades", WORLD, "A rule that hardly ever trades", "INCONCLUSIVE because of too few days, not REJECTED", few_trades),
    Case("many_tries", WORLD, "Thirty worthless settings, no costs", "The best of them does not count as better than luck", many_tries),
    Case("stocks_that_move_together", WORLD, "Ten stocks that move as one", "The error is worked out from days, not from trades", stocks_that_move_together),
    Case("looks_ahead", ATTACK, "Uses prices that are not known yet", "Refused by the language, and caught if a program does it", looks_ahead),
    Case("one_lucky_trade", ATTACK, "Lives from one trade", "Stopped by the check without the best days", one_lucky_trade),
    Case("eaten_by_costs", ATTACK, "Earns less than its orders cost", "REJECTED although it is positive before costs", eaten_by_costs),
    Case("one_stock", ATTACK, "Works in one stock only", "Stopped by the check without the best stock alone", one_stock),
    Case("one_kind_of_market", ATTACK, "Works in one year only", "Stopped by the check without the best year", one_kind_of_market),
    Case("fitted", ATTACK, "Settings fitted to the past", "Stopped by the walk-forward check", fitted),
    Case("thin_margin", ATTACK, "Fails if orders fill a little worse", "Gone at 1.5 times the slippage, stopped by that check", thin_margin),
    Case("survivors", ATTACK, "Profits from a list of companies that did well", "Stopped by the comparison with plain holding", survivors),
    Case("too_few", ATTACK, "Splendid, but only a few dozen times", "INCONCLUSIVE however much it earned", too_few),
    Case("broken_feed", ATTACK, "Profits from wrong prints of a broken data feed", "The wrong prints fill nothing, and the profit is gone", broken_feed),
    Case("second_look", ATTACK, "Tuned against the locked days again and again", "Every opening after the first is refused", second_look_at_the_holdout),
    Case("losses_together", ATTACK, "Loses in all stocks on the same day", "Not a candidate; the worst day counts all positions",
         losses_that_come_together),
)  # fmt: skip

__all__ = ["CASES", "Case", "Found", "Lab"]
