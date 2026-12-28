"""Kinds of days, what-if scenarios, several rules in one account."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from truthchecker.core.errors import InvalidRun
from truthchecker.core.sessions import Calendar
from truthchecker.data.dataset import Dataset, load_plan
from truthchecker.data.markets import Planted, invent
from truthchecker.data.tables import Tables
from truthchecker.evidence.paths import worst_fall
from truthchecker.research.bench import Bench
from truthchecker.research.experiment import Experiment, look_at_kinds
from truthchecker.research.leak import check_no_look_ahead, cut_after
from truthchecker.research.regimes import by_kind, classify, load_kinds
from truthchecker.research.registry import Registry
from truthchecker.research.scenarios import what_if, years
from truthchecker.research.thresholds import Thresholds, load_thresholds
from truthchecker.research.together import merge, together
from truthchecker.rules.series import TableSeries
from truthchecker.rules.spec import shipped
from truthchecker.trading.charges import load_charges
from truthchecker.trading.fills import load_fills

FINE: dict[str, Any] = {"coverage": {"share": 1.0}, "stock_list_status": "VERIFIED", "problems": []}


@pytest.fixture(scope="module")
def market(calendar: Calendar) -> Tables:
    return invent(tuple(calendar.full_days(date(2022, 1, 3), date(2025, 12, 31))), 8, seed=31, planted=Planted(40))


@pytest.fixture(scope="module")
def bench(market: Tables, config: Path) -> Bench:
    data = Dataset("Dtest", FINE, market, load_plan(config / "research.yaml"))
    return Bench(data, load_charges(config, "zerodha"), load_fills(config / "fills.yaml"))


@pytest.fixture(scope="module")
def th(config: Path) -> Thresholds:
    t = load_thresholds(config / "verdict.yaml")
    return replace(t, test=replace(t.test, draws=999), drawdown=replace(t.drawdown, paths=500))


# --- kinds of days ---------------------------------------------------------------------------------------------------


def test_every_day_has_one_kind_per_question(market: Tables, config: Path):
    for cells in classify(market, load_kinds(config / "regimes.yaml")).values():
        together_ = np.sum([on.astype(int) for on in cells.values()], axis=0)
        assert together_.max() == 1 and (together_[260:] == 1).all()


def test_kinds_only_use_what_is_known_at_the_open(market: Tables, config: Path, calendar: Calendar):
    """Everything after the first price of day 600 is replaced. The kinds up to that day stay."""
    other, d = invent(market.days, 8, seed=77), 600
    cols = {}
    for k in ("open", "high", "low", "close", "volume"):
        x = getattr(market, k).copy()
        x[:, d, 1:], x[:, d + 1 :] = getattr(other, k)[:, d, 1:], getattr(other, k)[:, d + 1 :]
        if k != "open":
            x[:, d, 0] = getattr(other, k)[:, d, 0]
        cols[k] = x
    before = market.before.copy()
    before[:, d + 1 :] = other.before[:, d + 1 :]
    kinds = load_kinds(config / "regimes.yaml")
    a, b = classify(market, kinds), classify(replace(market, **cols, before=before), kinds)
    changed = 0
    for q in a:
        for k in a[q]:
            np.testing.assert_array_equal(a[q][k][: d + 1], b[q][k][: d + 1], err_msg=f"{q}/{k}")
            changed += int((a[q][k][d + 1 :] != b[q][k][d + 1 :]).sum())
    assert changed > 100


def test_kinds_by_hand(calendar: Calendar, config: Path):
    days = tuple(calendar.full_days(date(2022, 1, 3), date(2023, 12, 29)))
    kinds = load_kinds(config / "regimes.yaml")
    rising = classify(invent(days, 8, seed=5, drift_bps_a_day=120), kinds)
    assert rising["Direction of the last month"]["rising"][60:].mean() > 0.8
    assert rising["Stocks above their 50-day average"]["most"][80:].mean() > 0.8
    t = invent(days, 8, seed=5)
    size = np.array(
        [np.mean([(t.high[i, j].max() - t.low[i, j].min()) / t.close[i, j, -1] for i in range(8)]) for j in range(len(days))]
    )
    lately = np.array([size[max(0, j - 20) : j].mean() if j >= 20 else np.nan for j in range(len(days))])
    for j in (300, 400, 480):
        past = lately[max(20, j - 250) : j]
        share = (past < lately[j]).mean()
        name = "calm" if share < 0.3333 else "wild" if share > 0.6667 else "usual"
        assert classify(t, kinds)["How much prices moved lately"][name][j], (j, share)


def test_a_difference_between_kinds_is_found_and_chance_is_not(th: Thresholds):
    rng = np.random.default_rng(3)
    on = rng.random(900) < 0.4
    cells = {"question": {"a": on, "b": ~on}}
    value = np.ones(900)
    real = by_kind(rng.normal(0, 1, 900) + np.where(on, 0.35, 0.0), value, cells, th.test)
    assert real[0]["differs"] < 0.01 and real[0]["a_day"] > real[1]["a_day"]
    false = sum(
        min(r["differs"] for r in by_kind(np.random.default_rng(k).normal(0, 1, 900), value, cells, th.test)) <= 0.05
        for k in range(40)
    )
    assert false <= 6
    assert by_kind(rng.normal(0, 1, 900), value, {"q": {"rare": np.arange(900) < 10}}, th.test)[0]["a_day"] is None


def test_looking_at_kinds_counts_as_trying(bench: Bench, th: Thresholds, config: Path, tmp_path: Path):
    r = Registry(tmp_path / "r.db", demo=True)
    x = Experiment(shipped()["morning_momentum"], bench, r, th, tmp_path)
    x.run(date(2026, 12, 28))
    before = r.tried(bench.calendar, th).count
    seen = look_at_kinds(x, load_kinds(config / "regimes.yaml"))
    assert len(seen["kinds"]) == 17 and r.tried(bench.calendar, th).count == before + 17
    look_at_kinds(x, load_kinds(config / "regimes.yaml"))
    assert r.tried(bench.calendar, th).count == before + 17  # looked at twice, counted once


# --- what if ---------------------------------------------------------------------------------------------------------


def test_scenarios(bench: Bench, th: Thresholds):
    s = shipped()["opening_breakout"].signals(bench.series, None, bench.allowed)[0]
    base = bench.trade(s, orders=1)
    b = base.books[0]
    rows = {r["name"]: r for r in what_if(bench, s, th)}
    year = 250 / len(base.net) / bench.capital
    assert rows["As measured"]["a_year"] == pytest.approx(b.net.sum() * year)
    assert rows["Charges 25% higher"]["a_year"] == pytest.approx((b.net.sum() - 0.25 * b.fees.sum()) * year)
    assert rows["One very bad day a year"]["a_year"] == pytest.approx((b.net.sum() - 0.05 / 250 * b.value.sum()) * year)
    slips = [rows[k]["a_year"] for k in ("As measured", "1.5 times the slippage", "2 times the slippage", "3 times the slippage")]
    assert slips == sorted(slips, reverse=True) and len({round(k, 6) for k in slips}) == 4
    assert rows["Every order five minutes later"]["a_year"] < rows["As measured"]["a_year"]  # the pattern fades
    assert rows["One signal in four is missed"]["trades"] < 0.85 * len(b)
    assert all(r["shows"] for r in rows.values())


def test_years(bench: Bench, th: Thresholds):
    x = np.random.default_rng(2).normal(0.0005, 0.01, 700)
    y = years(x, th)
    assert y["result"]["0.5"] == pytest.approx(250 * x.mean(), abs=0.03) and 0.1 < y["loses"] < 0.7
    assert y["largest_fall"]["0.05"] < y["largest_fall"]["0.95"] and y["losing_days_in_a_row"]["0.5"] >= 4


# --- the look-ahead check --------------------------------------------------------------------------------------------


def test_a_cut_takes_everything_later_away(market: Tables):
    t = cut_after(market, 100, 30)
    assert len(t.days) == 101 and np.isnan(t.close[:, 100, 31:]).all() and np.isfinite(t.close[:, 100, :31]).all()
    assert t.late is not None and np.isnan(t.late.open[:, 100, 31:]).all()
    assert np.isfinite(market.close[:, 100, 31:]).all()  # the original is untouched


def test_a_series_that_peeks_is_caught(market: Tables, monkeypatch: pytest.MonkeyPatch):
    s = shipped()["volume_breakout"]
    assert check_no_look_ahead(lambda t: s.signals(TableSeries(t))[0], market, 40, 3) > 0
    whole_day = lambda self, x, y: np.where(np.isfinite(x) & np.isfinite(y), x > y, -1)  # noqa: E731
    monkeypatch.setattr(TableSeries, "_crosses_above", whole_day)
    real = TableSeries._usual_turnover
    monkeypatch.setattr(
        TableSeries,
        "_usual_turnover",
        lambda self, n: np.asarray(real(self, n) * np.nansum(self.t.volume, axis=2, keepdims=True) / 1e6),
    )
    with pytest.raises(InvalidRun, match="looks into the future"):
        check_no_look_ahead(lambda t: s.signals(TableSeries(t))[0], market, 40, 3)


# --- several rules in one account ------------------------------------------------------------------------------------


def test_the_same_rule_twice_is_one_rule(bench: Bench):
    s = shipped()["morning_momentum"].signals(bench.series, None, bench.allowed)[0]
    r = together(bench, {"a": s, "b": s})
    assert r["correlation"][0][1] == pytest.approx(1.0)
    assert r["together"]["trades"] == len(bench.trade(s, orders=1).books[0])  # a stock is held once
    assert r["refused"]["the stock is already held"] > 0


def test_rules_share_the_money(bench: Bench):
    parts = {
        k: shipped()[k].signals(bench.series, None, bench.allowed)[0]
        for k in ("opening_breakout", "ema_trend", "volume_breakout")
    }
    whole, owner = merge(parts)
    assert len(whole) == sum(map(len, parts.values())) and np.bincount(owner).tolist() == [len(p) for p in parts.values()]
    r = together(bench, parts)
    joint = bench.trade(whole)
    assert r["together"]["most_money_used"] <= 1 and r["together"]["largest_fall"] == pytest.approx(worst_fall(joint.net))
    assert sum(r["part_of_result"].values()) == pytest.approx(joint.books[0].net.sum() / bench.capital)
    c = np.array(r["correlation"], float)
    np.testing.assert_allclose(c, c.T)
    assert sum(r["industries"].values()) == pytest.approx(1.0) and len(r["worst_days"]) == 5
    assert r["worst_days"][0]["together"] == pytest.approx(joint.net.min())
