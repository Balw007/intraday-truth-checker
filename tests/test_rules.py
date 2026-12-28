"""The strategy language and every series in it, compared with plain loops; hostile input; the shipped strategies."""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import date, timedelta
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from truthchecker.core.errors import RuleError
from truthchecker.core.sessions import SLOTS, Calendar
from truthchecker.data.markets import invent
from truthchecker.data.tables import Tables
from truthchecker.rules import language as lang
from truthchecker.rules.language import NO, UNKNOWN, YES, Names, check, parse, work_out
from truthchecker.rules.series import FIELDS, FUNCTIONS, PRICE_FIELDS, TableSeries
from truthchecker.rules.spec import MAX_VARIANTS, Strategy, shipped
from truthchecker.trading.engine import NEVER

from .first_bot import RULES

NAMES = Names(FIELDS, PRICE_FIELDS, FUNCTIONS, {"n": 3.0, "half": 0.5}, {})
CUT = {"open", "high", "low", "close", "volume"}


@pytest.fixture(scope="module")
def odd(calendar: Calendar) -> Tables:
    """Five stocks with everything that goes wrong in real data: a 1:2 split, faults, a missing day, bars without trades, a stock
    that is not in the index all the time."""
    t = invent(tuple(calendar.full_days(date(2022, 1, 3), date(2022, 6, 30))[:70]), stocks=5, seed=8)
    px = {k: getattr(t, k).copy() for k in CUT}
    footing, fault, member, before = t.footing.copy(), t.fault.copy(), t.member.copy(), t.before.copy()
    for k in ("open", "high", "low", "close"):
        px[k][0, :40] *= 2
    px["volume"][0, :40] /= 2
    footing[0, :40] = 0.5
    before[0, :40] *= 2
    fault[1, 30], fault[2, 33], fault[2, 34] = 20, 0, 60
    for x in px.values():
        x[3, 25] = np.nan
    fault[3, 25], before[3, 26] = 0, np.nan
    px["volume"][4, 45, 10:14] = 0
    member[4, :10] = False
    return replace(t, **px, footing=footing, fault=fault, member=member, before=before, late=None)


class Plain:
    """The same series for one stock, day and bar, straight from their definitions, with loops only."""

    def __init__(self, t: Tables):
        self.t = t

    def ok(self, i: int, d: int, b: int) -> bool:
        return bool(b < self.t.fault[i, d] and math.isfinite(self.t.close[i, d, b]))

    def bar(self, name: str, i: int, d: int, b: int) -> float:
        return float(getattr(self.t, name)[i, d, b]) if self.ok(i, d, b) else math.nan

    def today(self, name: str, i: int, d: int, b: int) -> list[float]:
        return [self.bar(name, i, d, k) for k in range(b + 1)]

    def rupees(self, i: int, d: int, b: int) -> float:
        return (
            (self.bar("high", i, d, b) + self.bar("low", i, d, b) + self.bar("close", i, d, b))
            / 3
            * float(self.t.volume[i, d, b])
        )

    def move(self, i: int, d: int, b: int) -> float:
        return self.bar("close", i, d, b) / self.bar("open", i, d, 0) - 1 if self.t.member[i, d] else math.nan

    def field(self, name: str, i: int, d: int, b: int) -> float:
        if name in PRICE_FIELDS:
            return self.bar(name, i, d, b)
        if name in ("bar", "minute"):
            return b if name == "bar" else 555 + 5 * b
        if name == "before":
            return float(self.t.before[i, d])
        if name in ("prev_high", "prev_low"):
            if d == 0 or (self.t.days[d] - self.t.days[d - 1]).days > 7:
                return math.nan
            values = self.whole(name[5:], i, d - 1)
            return (max if name == "prev_high" else min)(values) * self.foot(i, d - 1, d) if values else math.nan
        if name in ("market_move", "market_up", "industry_move"):
            every = [j for j in range(len(self.t.symbols)) if math.isfinite(self.move(j, d, b))]
            if name == "industry_move":
                own = [j for j in every if self.t.industry[j] == self.t.industry[i] and j != i]
                every = own or every
            moves = [self.move(j, d, b) for j in every]
            if not moves:
                return math.nan
            return 100 * (sum(m > 0 for m in moves) if name == "market_up" else sum(moves)) / len(moves)
        if not self.ok(i, d, b):
            return math.nan
        if name == "day_open":
            return self.bar("open", i, d, 0)
        if name in ("day_high", "day_low"):
            return (max if name == "day_high" else min)(self.today(name[4:], i, d, b))
        if name == "turnover":
            return self.rupees(i, d, b)
        rupees = sum(self.rupees(i, d, k) for k in range(b + 1))
        if name == "day_turnover":
            return rupees
        assert name == "vwap"
        return rupees / float(self.t.volume[i, d, : b + 1].sum())

    def foot(self, i: int, then: int, now: int) -> float:
        return float(self.t.footing[i, then] / self.t.footing[i, now])

    def whole(self, name: str, i: int, d: int) -> list[float]:
        return [float(x) for x in getattr(self.t, name)[i, d]] if self.t.fault[i, d] >= SLOTS else []

    def line(self, name: str, i: int, d: int, b: int, reach: int) -> list[float]:
        """Known bars of all days up to this one, seen from today. Nothing if the last `reach` of them go back too many sessions."""
        if not self.ok(i, d, b):
            return []
        at = [e for e in range(d + 1) for k in range(SLOTS if e < d else b + 1) if self.ok(i, e, k)]
        if len(at) < reach or d - at[-reach] > math.ceil(reach / 75 / 0.8) + 1:
            return []
        return [
            self.bar(name, i, e, k) * self.foot(i, e, d)
            for e in range(d + 1)
            for k in range(SLOTS if e < d else b + 1)
            if self.ok(i, e, k)
        ]

    def sessions(self, f: Any, n: int, i: int, d: int) -> list[float]:
        """f(day) of the n sessions before; empty if more than a fifth of them is unknown."""
        if d < n:
            return []
        got = [f(e) for e in range(d - n, d) if self.t.fault[i, e] >= SLOTS]
        return got if len(got) >= 0.8 * n else []

    def __call__(self, name: str, args: tuple[Any, ...], i: int, d: int, b: int) -> float:
        def x(k: int, f: str = "close") -> float:
            return self.field(f, i, d, k)

        def last(n: int, f: str = "close") -> list[float]:
            return [x(k, f) for k in range(b - n + 1, b + 1)] if b - n + 1 >= 0 else [math.nan]

        n = args[-1] if args and isinstance(args[-1], int) else 0
        t = self.t
        match name:
            case "abs":
                return abs(x(b) - x(b, "vwap"))
            case "min" | "max":
                a, c = x(b), x(b, "vwap")
                return math.nan if math.isnan(a + c) else (min if name == "min" else max)(a, c)
            case "prev":
                return x(b - n) if b >= n else math.nan
            case "average" | "stdev" | "highest" | "lowest":
                v = last(n)
                if any(math.isnan(k) for k in v):
                    return math.nan
                return {"average": mean, "stdev": spread, "highest": max, "lowest": min}[name](v)
            case "ema":
                v = [x(k) for k in range(b + 1)]
                e = v[0]
                for k in v[1:]:
                    e += 2 / (n + 1) * (k - e)
                return e if b >= n - 1 else math.nan
            case "crosses_above" | "crosses_below":
                way = 1 if name == "crosses_above" else -1
                now = way * (x(b) - x(b, "vwap"))
                then = way * (x(b - 1) - x(b - 1, "vwap")) if b else math.nan
                return UNKNOWN if math.isnan(now + then) else int(now > 0 and then <= 0)
            case "count":
                v, w = last(n), last(n, "vwap")
                return math.nan if any(math.isnan(k) for k in v + w) else sum(p > q for p, q in zip(v, w, strict=True))
            case "bars_since_first" | "at_first" | "highest_since_first" | "lowest_since_first":
                hits = [k for k in range(b + 1) if x(k) > x(0, "day_open") * 1.001]
                if not hits:
                    return math.nan
                if name == "bars_since_first":
                    return b - hits[0]
                if name == "at_first":
                    return x(hits[0], "low")
                v = [x(k, "low") for k in range(hits[0], b + 1)]
                return math.nan if any(math.isnan(k) for k in v) else (max if name == "highest_since_first" else min)(v)
            case "opening_high" | "opening_low":
                if b < n - 1 or not self.ok(i, d, b):
                    return math.nan
                return (max if name == "opening_high" else min)(x(k, name[8:]) for k in range(n))
            case "long_average" | "long_stdev" | "long_highest" | "long_lowest":
                v = self.line(args[0], i, d, b, n)[-n:]
                return (
                    math.nan
                    if len(v) < n
                    else {"long_average": mean, "long_stdev": spread, "long_highest": max, "long_lowest": min}[name](v)
                )
            case "long_ema":
                v = self.line(args[0], i, d, b, 3 * n)
                return math.nan if len(v) < 3 * n else smooth(v, 2 / (n + 1))
            case "rsi":
                v = self.line("close", i, d, b, 3 * n)
                steps = [0.0] + [q - p for p, q in pairwise(v)]
                if len(v) < 3 * n:
                    return math.nan
                up, down = smooth([max(k, 0) for k in steps], 1 / n), smooth([max(-k, 0) for k in steps], 1 / n)
                return 100 * up / (up + down)
            case "true_range":
                h, lo, c = (self.line(k, i, d, b, n) for k in ("high", "low", "close"))
                size = [max(h[k], c[max(k - 1, 0)]) - min(lo[k], c[max(k - 1, 0)]) for k in range(len(c))]
                return mean(size[-n:]) if len(size) >= n else math.nan
            case "usual_range":
                return mean(self.sessions(lambda e: (max(t.high[i, e]) - min(t.low[i, e])) / t.close[i, e, -1] * 100, n, i, d))
            case "usual_turnover":
                v = sorted(self.sessions(lambda e: self.rupees(i, e, b), n, i, d))
                return (v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2 if v else math.nan
            case "usual_day_turnover":
                return mean(self.sessions(lambda e: sum(self.rupees(i, e, k) for k in range(b + 1)), n, i, d))
            case "day_average":
                return mean(self.sessions(lambda e: t.close[i, e, -1] * self.foot(i, e, d), n, i, d))
            case "day_highest":
                return max(self.sessions(lambda e: max(t.high[i, e]) * self.foot(i, e, d), n, i, d), default=math.nan)
            case "day_lowest":
                return min(self.sessions(lambda e: min(t.low[i, e]) * self.foot(i, e, d), n, i, d), default=math.nan)
        raise AssertionError(f"no plain version of {name}")


def mean(v: list[float]) -> float:
    return sum(v) / len(v) if v else math.nan


def spread(v: list[float]) -> float:
    return math.sqrt(sum((k - mean(v)) ** 2 for k in v) / len(v))


def smooth(v: list[float], a: float) -> float:
    e = v[0]
    for k in v[1:]:
        e += a * (k - e)
    return e


CALLS: dict[str, list[tuple[str, tuple[Any, ...]]]] = {
    "abs": [("abs(close - vwap)", ())], "min": [("min(close, vwap)", ())], "max": [("max(close, vwap)", ())],
    "crosses_above": [("crosses_above(close, vwap)", ())], "crosses_below": [("crosses_below(close, vwap)", ())],
    "count": [("count(close > vwap, 6)", (6,))],
    "bars_since_first": [("bars_since_first(close > day_open * 1.001)", ())],
    **{k: [(f"{k}(low, close > day_open * 1.001)", ())] for k in ("at_first", "highest_since_first", "lowest_since_first")},
    **{k: [(f"{k}(close, {n})", (n,)) for n in (1, 7, 74)] for k in ("prev", "average", "stdev", "ema", "highest", "lowest")},
    **{k: [(f"{k}({n})", (n,)) for n in (1, 3)] for k in ("opening_high", "opening_low")},
    **{k: [(f"{k}({f}, {n})", (f, n)) for f, n in (("close", 5), ("low", 150))]
       for k in ("long_average", "long_ema", "long_stdev", "long_highest", "long_lowest")},
    **{k: [(f"{k}({n})", (n,)) for n in (5, 20)] for k in ("rsi", "true_range", "usual_range", "usual_turnover", "usual_day_turnover",
                                                          "day_average", "day_highest", "day_lowest")},
}  # fmt: skip


def worked_out(text: str, s: TableSeries) -> Any:
    tree = parse(text, "test")
    check(tree, NAMES, "test")
    return np.broadcast_to(work_out(tree, s, NAMES, {}), s.good.shape)


PLACES = [
    (i, d, b)
    for i in range(5)
    for d in (0, 1, 24, 25, 26, 30, 33, 34, 39, 40, 41, 45, 69)
    for b in (0, 1, 2, 6, 12, 19, 20, 73, 74)
]


@pytest.mark.parametrize("name", sorted(FIELDS))
def test_every_field_equals_its_definition(odd: Tables, name: str):
    got, plain = np.broadcast_to(TableSeries(odd).value(name), odd.open.shape), Plain(odd)
    for i, d, b in PLACES:
        assert got[i, d, b] == pytest.approx(plain.field(name, i, d, b), rel=1e-9, nan_ok=True), (i, d, b)


@pytest.mark.parametrize("name", sorted(FUNCTIONS))
def test_every_function_equals_its_definition(odd: Tables, name: str):
    s, plain, known = TableSeries(odd), Plain(odd), 0
    for text, args in CALLS[name]:
        got = worked_out(text, s)
        for i, d, b in PLACES:
            want = plain(name, args, i, d, b)
            assert got[i, d, b] == pytest.approx(want, rel=1e-7, abs=1e-6, nan_ok=True), (text, i, d, b)
            known += math.isfinite(want)
    assert known > 40


@pytest.mark.parametrize("name", [*sorted(FIELDS), *sorted(FUNCTIONS)])
def test_later_prices_never_change_a_value(odd: Tables, calendar: Calendar, name: str):
    """All bars after day 45, bar 30 are replaced. Everything up to there stays the same, to the last digit."""
    other, d, b = invent(odd.days, stocks=5, seed=99), 45, 30
    cols = {}
    for k in CUT:
        x = getattr(odd, k).copy()
        x[:, d, b + 1 :], x[:, d + 1 :] = getattr(other, k)[:, d, b + 1 :], getattr(other, k)[:, d + 1 :]
        cols[k] = x
    before, fault = odd.before.copy(), odd.fault.copy()
    before[:, d + 1 :], fault[:, d + 1 :] = 1.0, 33
    changed = replace(odd, **cols, before=before, fault=fault)
    for text in [name] if name in FIELDS else [c[0] for c in CALLS[name]]:
        x, y = worked_out(text, TableSeries(odd)), worked_out(text, TableSeries(changed))
        np.testing.assert_array_equal(x[:, :d], y[:, :d])
        np.testing.assert_array_equal(x[:, d, : b + 1], y[:, d, : b + 1])
        assert name in ("bar", "minute") or not np.array_equal(x[:, d:], y[:, d:], equal_nan=True)


def test_a_new_high_is_equal_to_itself(odd: Tables):
    """Footings that are no power of two, as after a demerger, must not turn a bar's own price into another one, and events of later
    years must not change anything."""
    for part in (1.0, 0.9079, 1 / 3):
        t = replace(odd, footing=odd.footing * part)
        s = TableSeries(t)
        new = worked_out("close >= long_highest(close, 20)", s)
        for i, d in ((0, 50), (2, 20), (4, 60)):
            for b in range(SLOTS):
                last = [float(t.close[i, e, k]) for e in (d - 1, d) for k in range(SLOTS if e < d else b + 1) if s.good[i, e, k]][
                    -20:
                ]
                assert (new[i, d, b] == YES) == (last[-1] >= max(last)), (part, i, d, b)
        for name in (
            "long_average(close, 60)",
            "long_ema(low, 9)",
            "rsi(14)",
            "true_range(20)",
            "day_average(10)",
            "prev_high",
            "day_lowest(20)",
        ):
            np.testing.assert_array_equal(worked_out(name, s), worked_out(name, TableSeries(odd)))


def test_nothing_reaches_back_over_a_long_gap(odd: Tables):
    cols = {k: getattr(odd, k).copy() for k in CUT}
    for x in cols.values():
        x[0, 20:45] = np.nan
    fault = odd.fault.copy()
    fault[0, 20:45] = 0
    s = TableSeries(replace(odd, **cols, fault=fault))
    for text, sessions_needed in (
        ("long_average(close, 60)", 1),
        ("rsi(14)", 1),
        ("true_range(20)", 1),
        ("long_ema(close, 50)", 2),
    ):
        x = worked_out(text, s)[0]
        assert np.isfinite(x[19, 74]) and np.isnan(x[45, 0]) and np.isfinite(x[45 + sessions_needed, 74]), text


def test_an_average_of_one_bar_is_the_bar(odd: Tables):
    s = TableSeries(odd)
    np.testing.assert_allclose(worked_out("long_ema(close, 1)", s)[4, 5:40], odd.close[4, 5:40])
    assert set(np.unique(worked_out("rsi(1)", s)[4, 5:40])) <= {0.0, 50.0, 100.0}


# --- the language ----------------------------------------------------------------------------------------------------


def test_unknown_is_never_taken_for_yes(odd: Tables):
    s = TableSeries(odd)
    b = 1  # the average of three bars is not known yet
    for text, want in {
        "average(close, 3) > 0": UNKNOWN, "not average(close, 3) > 0": UNKNOWN, "average(close, 3) > 0 or close > 0": YES,
        "average(close, 3) > 0 and close < 0": NO, "average(close, 3) > 0 and close > 0": UNKNOWN,
        "not (average(close, 3) > 0 or close > 0)": NO, "0 < close < average(close, 3)": UNKNOWN, "close < 0 < average(close, 3)": NO,
        "close / 0 > 1": UNKNOWN,
    }.items():  # fmt: skip
        assert worked_out(text, s)[0, 0, b] == want, text


def test_arithmetic_and_parameters(odd: Tables):
    s = TableSeries(odd)
    c = float(odd.close[0, 0, 10])
    o = float(odd.open[0, 0, 10])
    for text, want in {
        "close + open * 2 - 1": c + 2 * o - 1,
        "-(close - open) / half": (o - c) / 0.5,
        "prev(close, n)": odd.close[0, 0, 7],
    }.items():
        assert worked_out(text, s)[0, 0, 10] == pytest.approx(want)


ATTACKS = [
    "__import__('os').system('id')", "close.__class__", "().__class__.__bases__[0].__subclasses__()", "open('/etc/passwd').read()",
    "[x for x in (1,2)]", "lambda: 1", "close[1]", "close[-1]", "prev(close, -1)", "prev(close, 0)", "prev(close, 1.5)",
    "prev(close, minute)", "9**9**9", "'a'*999999999", "highest(close, 100000000)", "exec('1')", "eval(close)", "f'{close}'",
    "close if 1 else open", "(x := 1)", "close @ open", "min(close, open, key=abs)", "min(*close)", "True", "None", "1e999",
    "close.tofile('x')", "future(close, 1)", "(" * 200 + "1" + ")" * 200, "close+" * 90 + "1", "a" * 500, "close; import os",
    "close\n+1; 2", "`id`", "$(id)", "abs(" * 13 + "close" + ")" * 13, "close == open", "close != open", "close is open", "close in open",
    "close > 1 # and more", "ｃｌｏｓｅ > 1", "1" + "0" * 390 + " > 1", "close // 2", "close % 2", "close << 2", "~close", "+close", "1j", "b'x'", "...", "close and open", "not close", "(close > 1) + 1",
    "abs(close > 1)", "highest(close > 1, 3)", "count(close, 3)", "long_average(close + 1, 5)", "long_average(vwap, 5)", "opening_high(half)",
    "opening_high()", "opening_high", "unknown_name", "", "   ", "await close", "yield", "{1: 2}", "{1}", "(1, 2)",
]  # fmt: skip


@pytest.mark.parametrize("text", ATTACKS, ids=range(len(ATTACKS)))
def test_everything_else_is_refused(text: str):
    with pytest.raises(RuleError):
        check(parse(text, "test"), NAMES, "test")


def test_nothing_is_ever_executed():
    """The package never uses the ways in which Python runs text."""
    for path in (Path(lang.__file__).parent).glob("*.py"):
        tree = __import__("ast").parse(path.read_text(encoding="utf-8"))
        names = {
            n.func.id for n in __import__("ast").walk(tree) if type(n).__name__ == "Call" and type(n.func).__name__ == "Name"
        }
        assert not names & {"eval", "exec", "compile", "__import__", "globals", "locals", "setattr"}


# --- strategy files --------------------------------------------------------------------------------------------------

FILE = """
schema: 1
id: test_rule
version: 1
title: Test
family: test_family
kind: other
about: A rule for tests.
params:
  far: {value: 1, min: 0.5, max: 4, try: [1, 2]}
  bars: {value: 3, min: 1, max: 12, try: [3, 6]}
let: {top: opening_high(bars)}
entry: {from: "10:00", until: "14:00", long: close > top}
exit: {stop_distance: far * 10, target_distance: 30}
"""


def test_a_strategy_file_is_read():
    x = Strategy(FILE)
    assert x.doc.entry.start == 600 and x.defaults == {"far": 1, "bars": 3}
    assert x.variants() == [{"far": 1, "bars": 3}, {"far": 1, "bars": 6}, {"far": 2, "bars": 3}, {"far": 2, "bars": 6}]
    assert "Buy when close > top" in x.in_words()


@pytest.mark.parametrize("old, new, why", [
    ("title: Test", "titel: Test", "titel"),
    ("title: Test", "title: Test\ntitle: Twice", "twice"),
    ("schema: 1", "schema: 2", "schema"),
    ("id: test_rule", "id: ../../etc", "id must"),
    ("kind: other", "kind: magic", "kind"),
    ("far * 10", "10", "far: defined but never used"),
    ("close > top", "close", "must be a condition"),
    ("far * 10", "far > 10", "must be a number"),
    ('from: "10:00"', 'from: "14:05"', "in this order"),
    ('until: "14:00"', 'until: "15:00"', "between"),
    ('from: "10:00"', 'from: "10:01"', "full five minutes"),
    ("long: close > top", "rank: top", "needs a `long` or a `short`"),
    ("target_distance: 30", "target_distance: 30, long: {target: top}", "not both"),
    ("target_distance: 30", "target_distance: 30, hold: 0", "hold"),
    ("value: 1, min: 0.5", "value: 9, min: 0.5", "between min and max"),
    ("try: [3, 6]", "try: [3, 3.5]", "whole number"),
    ("try: [3, 6]", "try: [3, 3]", "twice"),
    ("try: [1, 2]", "try: [1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2, 2.1, 2.2, 2.3, 2.4, 2.5]", "at most"),
    ("{top: opening_high(bars)}", "{top: opening_high(bars), close: top}", "cannot be used as a name"),
    ("{value: 1, min: 0.5, max: 4, try: [1, 2]}", "{value: 1, min: 0.5, max: 4, values: [1, 2]}", "it is called 'try'"),
    ('from: "10:00"', 'start: "10:00"', "it is called 'from'"),
    ("{top: opening_high(bars)}", "{top: later * 2, later: opening_high(bars)}", "unknown name 'later'"),
    ("{top: opening_high(bars)}", "{top: '!!python/object/apply:os.system'}", "not allowed"),
    ("about: A rule for tests.", "about: !!python/object/apply:os.system ['id']", "could not determine a constructor"),
    ("about: A rule for tests.", "about: &a x\nlet2: *a", "anchors and aliases are not allowed"),
])  # fmt: skip
def test_faulty_files_are_refused_with_a_reason(old: str, new: str, why: str):
    assert old in FILE
    with pytest.raises(RuleError, match=why.replace("(", r"\(")):
        Strategy(FILE.replace(old, new))


def test_a_huge_search_is_refused_before_it_is_built():
    many = ", ".join(str(k) for k in range(10))
    params = "".join(f"  p{k}: {{value: 1, min: 0, max: 10, try: [{many}]}}\n" for k in range(12))
    text = FILE.replace("params:\n", "params:\n" + params).replace("  far:", "  far:", 1)
    text = text.replace("  bars: {value: 3, min: 1, max: 12, try: [3, 6]}\n", "").replace(
        "opening_high(bars)", " + ".join(f"p{k}" for k in range(12))
    )
    with pytest.raises(RuleError, match=r"at most 12 parameters|combinations"):
        Strategy(text)


def test_deep_or_endless_files_are_refused():
    for text in ("[" * 5000, "{a: " * 3000, "schema: 1" + "0" * 5000):
        with pytest.raises(RuleError):
            Strategy(text)


def test_only_known_values_within_their_limits(odd: Tables):
    x = Strategy(FILE)
    for values in ({"fra": 2}, {"far": 9}, {"far": float("nan")}):
        with pytest.raises(RuleError, match="within its limits"):
            x.signals(TableSeries(odd), values)


def test_a_large_file_is_refused():
    with pytest.raises(RuleError, match="64 KB"):
        Strategy(FILE + "#" * 70_000)


def test_the_fingerprint_follows_the_logic_not_the_words():
    a = Strategy(FILE).logic
    assert Strategy(FILE.replace("title: Test", "title: Another name").replace("A rule for tests", "Words")).logic == a
    assert Strategy(FILE.replace("value: 1,", "value: 2,")).logic == a  # values belong to the variant, not to the logic
    assert Strategy(FILE.replace("close > top", "close >= top")).logic != a
    assert Strategy(FILE.replace("14:00", "13:55")).logic != a


def test_signals_come_from_members_on_trusted_bars_only(odd: Tables):
    text = (
        FILE.replace("close > top", "close > top or close <= top")
        .replace("far * 10", "far * close / 100")
        .replace("30}", "close / 50}")
    )
    sig, _ = Strategy(text).signals(TableSeries(odd))
    found = {(int(i), int(d)) for i, d in zip(sig.stock, sig.day, strict=True)}
    assert set(sig.bar.tolist()) == {8}  # the bar that ends at 10:00
    for i in range(5):
        for d in range(70):
            assert ((i, d) in found) == bool(odd.member[i, d] and odd.fault[i, d] > 8 and np.isfinite(odd.close[i, d, 8])), (i, d)
    allowed = np.zeros(odd.fault.shape, bool)
    allowed[2, 50] = True
    only, _ = Strategy(text).signals(TableSeries(odd), allowed=allowed)
    assert [(int(only.stock[0]), int(only.day[0]))] == [(2, 50)] and len(only) == 1


def test_several_signals_a_day_keep_their_distance(odd: Tables):
    text = FILE.replace("close > top", "close > top or close <= top").replace("until:", "per_day: 3, pause: 5, until:")
    sig, _ = Strategy(text).signals(TableSeries(odd))
    mine = sig.bar[(sig.stock == 0) & (sig.day == 3)]
    assert mine.tolist() == [8, 13, 18]


def test_both_sides_at_once_is_no_trade(odd: Tables):
    text = FILE.replace("long: close > top}", "long: close > 0, short: close > 1}").replace("{top: opening_high(bars)}", "{}").replace(
        "  bars: {value: 3, min: 1, max: 12, try: [3, 6]}\n", "")  # fmt: skip
    sig, dropped = Strategy(text).signals(TableSeries(odd))
    assert len(sig) == 0 and dropped["both sides at once"] > 200


def test_stop_and_target_lie_on_prices_of_the_exchange(odd: Tables):
    text = FILE.replace("far * 10", "far * 10.013").replace("target_distance: 30", "target_distance: 30.013").replace(
        "long: close > top}", "long: close > top, short: close < top}")  # fmt: skip
    sig, _ = Strategy(text).signals(TableSeries(odd))
    tick = odd.tick[sig.stock, sig.day]
    for level, gap in ((sig.stop, 10.013), (sig.target, 30.013)):
        steps = level / tick
        np.testing.assert_allclose(steps, np.round(steps), atol=1e-6)
        assert ((np.abs(level - sig.price) >= gap - 1e-9) & (np.abs(level - sig.price) < gap + tick)).all()


def test_senseless_stops_are_dropped_and_counted(odd: Tables):
    text = FILE.replace("exit: {stop_distance: far * 10, target_distance: 30}", "exit: {long: {stop: top * far}}")
    sig, dropped = Strategy(text).signals(TableSeries(odd), {"far": 2})
    assert len(sig) == 0 and dropped["no sensible stop"] > 100


def test_the_exit_condition_counts_from_the_entry_on(odd: Tables):
    text = FILE.replace("target_distance: 30}", "long: {when: close < top}}").replace("close > top}", "close > top}")
    s = TableSeries(odd)
    sig, _ = Strategy(text).signals(s)
    top = worked_out("opening_high(3)", s)
    assert len(sig) > 50
    for k in range(len(sig)):
        i, d, b = int(sig.stock[k]), int(sig.day[k]), int(sig.bar[k])
        want = next((c for c in range(b + 1, SLOTS) if s.good[i, d, c] and odd.close[i, d, c] < top[i, d, c]), NEVER)
        assert sig.leave_after[k] == want


def test_every_option_of_the_file_arrives(odd: Tables):
    text = FILE.replace("close > top}", "close > top, short: close < top, rank: turnover, max_chase: 0.25}").replace(
        "target_distance: 30}", "hold: 7, long: {when: close < top}, short: {when: close > day_open}}")  # fmt: skip
    s = TableSeries(odd)
    sig, _ = Strategy(text).signals(s)
    assert sig.chase == 0.25 and set(sig.hold.tolist()) == {7} and {1, -1} == set(sig.side.tolist())
    np.testing.assert_allclose(sig.rank, worked_out("turnover", s)[sig.stock, sig.day, sig.bar])
    top, first = worked_out("opening_high(3)", s), worked_out("day_open", s)
    for k in range(len(sig)):
        i, d, b = int(sig.stock[k]), int(sig.day[k]), int(sig.bar[k])
        gone = odd.close[i, d] < top[i, d] if sig.side[k] > 0 else odd.close[i, d] > first[i, d]
        assert sig.leave_after[k] == next((c for c in range(b + 1, SLOTS) if s.good[i, d, c] and gone[c]), NEVER)


def test_the_session_before_is_not_one_of_long_ago(odd: Tables):
    """Between two sessions of the table lies more than a year, as at the seam of two downloads."""
    days = tuple(d if k < 30 else d + timedelta(days=400) for k, d in enumerate(odd.days))
    s = TableSeries(replace(odd, days=days))
    assert np.isfinite(worked_out("prev_high", s)[:, 29]).any() and np.isnan(worked_out("prev_high", s)[:, 30]).all()


# --- shipped strategies ----------------------------------------------------------------------------------------------


def test_all_kinds_of_strategies_are_there():
    all_ = shipped()
    kinds = {s.doc.kind for s in all_.values()}
    assert kinds >= {
        "opening-range breakout",
        "momentum",
        "trend following",
        "mean reversion",
        "volatility breakout",
        "volume confirmation",
    }
    assert all(len(s.variants()) <= MAX_VARIANTS and s.defaults.items() for s in all_.values())
    assert len({s.logic for s in all_.values()}) == len(all_)


@pytest.mark.parametrize("key, name, values", [
    ("breakout_1r", "opening_breakout", {"reward": 1}), ("breakout_2r", "opening_breakout", {"reward": 2}),
    ("reversal_1r", "failed_breakout", {}), ("momentum_1r", "morning_momentum", {"reward": 1}),
    ("momentum_2r", "morning_momentum", {"reward": 2}), ("afternoon_1r", "afternoon_trend", {}), ("stretch_1r", "stretched_move", {}),
])  # fmt: skip
def test_the_seven_rules_of_the_first_bot_are_the_same_as_before(
    calendar: Calendar, key: str, name: str, values: dict[str, float]
):
    """The old code is the check: same bar, same side, and stop and target within a price step."""
    t = invent(tuple(calendar.full_days(date(2022, 1, 3), date(2022, 9, 30))), stocks=8, seed=3, bar_bps=14)
    sig, dropped = shipped()[name].signals(TableSeries(t), values)
    found = {(int(sig.stock[k]), int(sig.day[k])): k for k in range(len(sig))}
    minutes, n = np.arange(SLOTS) * 5 + 555, 0
    for i in range(8):
        for d in range(len(t.days)):
            hit = RULES[key](minutes, *(getattr(t, c)[i, d] for c in ("open", "high", "low", "close")))
            k = found.get((i, d))
            assert (hit is None) == (k is None), (i, d, hit)
            if hit is None or k is None:
                continue
            bar, order = hit
            n += 1
            assert bar == sig.bar[k] and (order.side == "long") == (sig.side[k] == 1)
            assert abs(order.stop - sig.stop[k]) <= 0.05 + 1e-9
            assert -1e-9 <= abs(sig.target[k] - sig.price[k]) - order.distance <= 0.05 + 1e-9
    assert n > 60 and not dropped


@pytest.mark.parametrize("name", sorted(shipped()))
def test_shipped_strategies_do_not_look_ahead(odd: Tables, name: str):
    """Cut the tables after each of several bars: the signals up to there are the same."""
    s = shipped()[name]
    whole, _ = s.signals(TableSeries(odd))
    for d, b in ((30, 25), (45, 40), (60, 50), (69, 60)):
        cols = {k: getattr(odd, k).copy() for k in CUT}
        for x in cols.values():
            x[:, d, b + 1 :], x[:, d + 1 :] = np.nan, np.nan
        cut, _ = s.signals(TableSeries(replace(odd, **cols)))
        now = (whole.day < d) | ((whole.day == d) & (whole.bar <= b))
        for k in ("stock", "day", "bar", "side", "price", "stop", "target", "rank"):
            np.testing.assert_array_equal(getattr(whole, k)[now], getattr(cut, k))
