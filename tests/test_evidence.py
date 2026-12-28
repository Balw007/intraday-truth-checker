"""Statistics against reference numbers that were worked out with slow separate code or are published, and against worlds in which
the truth is known."""

from __future__ import annotations

import itertools
import math
from datetime import date, timedelta

import numpy as np
import pytest

from truthchecker.core.errors import InvalidRun
from truthchecker.evidence import blocks as bl
from truthchecker.evidence.blocks import blocks, drawn_t, holm, luck, luck_of_all, usable
from truthchecker.evidence.metrics import TradeColumns, exposure, lo_factor, of_days, of_trades
from truthchecker.evidence.overfit import deflated_sharpe, expected_best, overfit, sharpe_probability
from truthchecker.evidence.paths import falls, losing_streak, worst_fall, year_orders
from truthchecker.evidence.walk import walk_forward

X = np.array([120, -80, 45, 0, -60, 200, -150, 30, 75, -20, 0, 90, -110, 60, 15, -35, 140, -95, 55, 10], float)
A = np.array([3, -1, 4, 1, -2, 5, 2, -3], float)
C = np.array([1, -2, 0, 3, 1, -1, 2, 1], float)


def test_r1_block_error():
    b = blocks(X, 5)
    assert b.count == 4 and b.mean[0] == 14.5 and b.error[0] == pytest.approx(6.479776, abs=1e-6)
    assert b.t[0] == pytest.approx(2.237732, abs=1e-6)
    assert ((b.sums[:, 0] - 5 * 14.5) ** 2).mean() == pytest.approx(4198.75)


def test_r2_single_draws():
    ts = drawn_t(blocks(X, 5), np.array([[0, 5, 10, 15], [3, 3, 17, 9], [19, 1, 7, 12]]))
    np.testing.assert_allclose(ts[:, 0], [0.0, -22.0, 1.723109], atol=1e-6)


def test_r3_and_r4_all_possible_draws():
    b = blocks(np.column_stack([A, C]), 2)
    assert b.t == pytest.approx([1.678509, 1.259882], abs=1e-6)
    ts = drawn_t(b, np.array(list(itertools.product(range(8), repeat=4))))
    assert int((ts[:, 0] >= b.t[0] - 1e-12).sum()) == 420
    top = ts.max(axis=1)
    assert [int((top >= t - 1e-12).sum()) for t in b.t] == [919, 1231]


def test_r6_to_r9_sharpe_formulas():
    assert [round(expected_best(n, 1.0), 6) for n in (2, 10, 20, 100, 1000)] == [0.519755, 1.574598, 1.900708, 2.530603, 3.255122]
    day = 2.5 / math.sqrt(250)
    for tries, skew, kurtosis, want in ((100, -3, 10, 0.9004), (46, -3, 10, 0.9505), (88, 0, 3, 0.9505)):
        hurdle = expected_best(tries, 0.5 / 250)
        assert sharpe_probability(day, hurdle, 1250, skew, kurtosis) == pytest.approx(want, abs=1e-4)
    assert expected_best(100, 0.5 / 250) == pytest.approx(0.1132, abs=1e-4)
    assert expected_best(100, 0.15**2) == pytest.approx(0.379590, abs=1e-6)
    assert sharpe_probability(1.5 / math.sqrt(12), 0.379590, 60, -1, 6) == pytest.approx(0.6247, abs=1e-4)
    assert deflated_sharpe(X, 1, 0.0) == pytest.approx(0.763175, abs=1e-6)


def test_r14_overfitting():
    p = np.array([[1, 0, 2], [2, -1, 0], [-1, 1, 1], [0, 2, -1], [3, 1, 0], [-2, 0, 1], [1, 1, -1], [2, -1, 3]], float)
    got = overfit(p, 4)
    assert got is not None and got.probability == pytest.approx(4 / 6) and got.splits == 6
    assert overfit(p[:, :1], 4) is None


def test_r15_falls():
    y = np.array([100, -50, 20, -100, 0], float)
    assert worst_fall(y) == 130
    every = falls(y, np.array(list(itertools.product(range(5), repeat=5))))
    assert np.quantile(every, 0.95) == 300 and every.mean() == pytest.approx(134.0832, abs=1e-4)
    assert worst_fall(np.array([-10.0, 5, 5])) == 10  # the start counts as the first high point
    assert losing_streak(np.array([1.0, -1, -2, 0, -1, -1, -1, 5])) == 3


def test_r16_and_r17_measures():
    d = of_days(X / 10_000)
    assert d["sortino"] == pytest.approx(4.362012, abs=1e-6) and d["largest_fall"] == pytest.approx(0.015)
    assert d["calmar"] == pytest.approx(24.166667, abs=1e-6) and d["sharpe"] == pytest.approx(2.592028, abs=1e-6)
    t = of_trades(TradeColumns(X, np.full(20, 1000.0), X + 5, np.full(20, 2.0), np.full(20, 3.0), np.full(20, 30.0)), 10, 10_000)
    assert t["profit_factor"] == pytest.approx(1.527273, abs=1e-6) and t["trades_a_day"] == 2
    assert (
        t["win_rate"] == 11 / 20 and t["average_win"] == pytest.approx(840 / 11) and t["average_loss"] == pytest.approx(-550 / 9)
    )
    assert t["expectancy"] == 14.5 and t["expectancy_bps"] == pytest.approx(145) and t["turnover"] == pytest.approx(0.2)
    assert t["costs_to_gross_profit"] == pytest.approx(100 / 390) and t["losing_trades_in_a_row"] == 1
    assert [round(lo_factor(r, 12), 2) for r in (-0.2, 0, 0.2)] == [4.17, 3.46, 2.88]
    assert [round(lo_factor(r), 2) for r in (0, 0.1, 0.2)] == [15.81, 14.31, 12.92]
    assert exposure(np.array([[0, 5000.0], [10_000, 5000]]), 10_000) == 0.5


def test_measures_without_trades_losses_or_profit():
    assert of_trades(TradeColumns(*(np.zeros(0),) * 6), 10, 1e4) == {"trades": 0}
    only = of_trades(
        TradeColumns(np.array([5.0]), np.array([100.0]), np.array([6.0]), *(np.array([0.5]),) * 2, np.array([5.0])), 1, 1e4
    )
    assert only["profit_factor"] is None and only["average_loss"] is None
    lost = of_trades(
        TradeColumns(np.array([-5.0]), np.array([100.0]), np.array([-4.0]), *(np.array([0.5]),) * 2, np.array([5.0])), 1, 1e4
    )
    assert lost["costs_to_gross_profit"] is None and lost["profit_factor"] == 0
    flat = of_days(np.zeros(30))
    assert flat["sharpe"] is None and flat["sortino"] is None and flat["calmar"] is None and flat["largest_fall"] == 0
    with pytest.raises(InvalidRun):
        of_days(np.array([1.0, np.nan]))


# --- behaviour of the test -------------------------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_a_number_that_is_none_makes_the_run_invalid(bad: float):
    x = np.random.default_rng(0).normal(size=200)
    x[77] = bad
    with pytest.raises(InvalidRun):
        luck(x, None, 0, 10, 199, 1)
    with pytest.raises(InvalidRun):
        luck(np.random.default_rng(1).normal(size=200), x[:, None], 0, 10, 199, 1)
    with pytest.raises(InvalidRun):
        walk_forward(x[:, None], DAYS[:200], date(2022, 6, 1), 5)


def test_constant_and_empty_series():
    assert luck(np.zeros(200), None, 0, 10, 199, 1).corrected == 1.0
    with pytest.raises(InvalidRun, match="same result every day"):
        blocks(np.full(200, 0.1), 10)
    with pytest.raises(InvalidRun, match="too few"):
        blocks(np.ones(15), 10)


def test_units_do_not_matter():
    x = np.random.default_rng(3).normal(0.1, 1, 300)
    a, b = (luck(x * k, None, 0, 10, 999, 7) for k in (1, 5e5))
    assert a.alone == b.alone and a.t == pytest.approx(b.t)


def test_what_trying_costs():
    """Copies cost nothing, other ideas do, clear losers do not, tries without a series count in full."""
    rng = np.random.default_rng(5)
    x = rng.normal(0.12, 1, 700)
    one = luck(x, None, 0, 10, 1999, 7)
    assert one.alone == one.corrected and one.compared == 1
    copies = luck(x, np.repeat(x[:, None], 20, axis=1), 0, 10, 1999, 7)
    assert copies.corrected == one.corrected
    ideas = luck(x, rng.normal(0, 1, (700, 20)), 0, 10, 1999, 7)
    assert ideas.corrected > one.corrected and ideas.alone == one.alone and ideas.compared + ideas.clear_losers == 21
    losers = luck(x, rng.normal(-0.5, 1, (700, 100)), 0, 10, 1999, 7)
    assert losers.corrected == one.corrected and losers.clear_losers == 100
    lost = luck(x, None, 4, 10, 1999, 7)
    assert lost.corrected == pytest.approx(5 * one.alone) and lost.by_number == 4


def test_a_clear_loser_never_profits_from_leaving_the_maximum():
    x = np.random.default_rng(6).normal(-0.3, 1, 700)
    got = luck(x, None, 0, 10, 999, 7)
    assert got.t < -2 and got.corrected > 0.95


def simulate(make: object, runs: int, tries: int = 1) -> float:
    rng, passed = np.random.default_rng(11), 0
    for k in range(runs):
        x = make(rng)  # type: ignore[operator]
        passed += luck(x[:, 0], x[:, 1:] if tries > 1 else None, 0, 10, 399, k).corrected <= 0.05
    return passed / runs


def linked(rng: np.random.Generator, r: float, mean: float = 0.0, days: int = 720) -> np.ndarray:
    e = rng.normal(size=days)
    for k in range(1, days):
        e[k] = r * e[k - 1] + math.sqrt(1 - r * r) * e[k]
    return (e + mean)[:, None]


@pytest.mark.slow
def test_worthless_rules_pass_about_as_often_as_promised():
    """5% is promised. 1,000 runs, so the count itself is uncertain by about 1.4 points."""
    assert 0.03 <= simulate(lambda g: g.normal(size=(720, 1)), 1000) <= 0.08
    assert 0.03 <= simulate(lambda g: linked(g, 0.2), 1000) <= 0.08


@pytest.mark.slow
def test_a_real_edge_is_found():
    """Daily Sharpe ratio 0.10 over 720 days: the formula Phi(0.1 sqrt(720) - 1.645) gives 85%."""
    assert 0.80 <= simulate(lambda g: g.normal(0.1, 1, size=(720, 1)), 400) <= 0.90


@pytest.mark.slow
def test_the_best_of_twenty_worthless_rules_does_not_pass():
    def best_first(g: np.random.Generator) -> np.ndarray:
        x = g.normal(size=(720, 20)) + g.normal(size=(720, 1))  # they resemble each other
        return x[:, np.argsort(-x.mean(axis=0) / x.std(axis=0))]

    assert simulate(best_first, 400, 20) <= 0.08
    assert simulate(best_first, 400) > 0.12  # without the correction


def test_usable():
    active = np.zeros(200, bool)
    active[:120] = True
    x = np.where(active, 1.0, 0.0)
    assert usable(x, active, 10, 100, 0.5) and not usable(x, active, 10, 121, 0.5) and not usable(x, active, 10, 100, 0.7)


def test_holm():
    assert holm([0.01, 0.04, 0.03], 0.05) == [True, False, False]
    assert holm([0.01, 0.024, 0.049], 0.05) == [True, True, True]
    assert holm([0.02], 0.05) == [True] and holm([float("nan")], 0.05) == [False] and holm([], 0.05) == []


def test_bounds_come_from_t_with_blocks_minus_one():
    b = blocks(X, 5)
    assert b.bound(0.975)[0] == pytest.approx(14.5 + 3.182446 * 6.479776, abs=1e-4)
    assert b.bound(0.025)[0] == pytest.approx(14.5 - 3.182446 * 6.479776, abs=1e-4)


# --- walk-forward ----------------------------------------------------------------------------------------------------

DAYS = tuple(d for d in (date(2022, 1, 3) + timedelta(k) for k in range(1459)) if d.weekday() < 5)


def test_walk_forward_by_hand():
    """Setting 0 works in 2022 only, setting 1 from 2023 on. The choice follows with a delay and never sees the test days."""
    rng = np.random.default_rng(9)
    y = np.array([d.year for d in DAYS])
    x = rng.normal(0, 1, (len(DAYS), 2))
    x[:, 0] += np.where(y == 2022, 0.6, -0.6)
    x[:, 1] += np.where(y == 2022, -0.6, 0.6)
    w = walk_forward(x, DAYS, date(2023, 1, 1), 5)
    assert [f.name for f in w.folds][:2] == ["2023 Q1", "2023 Q2"] and len(w.folds) == 12
    for f in w.folds:
        assert f.first - f.train_end == 5 and DAYS[f.first].month in (1, 4, 7, 10)
        s = x[: f.train_end].mean(axis=0) / x[: f.train_end].std(axis=0, ddof=1)
        assert f.chosen == (int(np.argmax(s)) if s.max() > 0 else None)
    assert w.folds[0].chosen == 0 and w.folds[-1].chosen == 1 and w.final == 1 and w.used == [0, 1]
    joined = w.join(x)
    assert len(joined) == len(w.days) == int((y >= 2023).sum())
    assert joined[0] == x[w.folds[0].first, 0] and joined[-1] == x[-1, 1]


def test_walk_forward_never_looks_at_the_quarter_it_trades():
    x = np.random.default_rng(1).normal(0, 1, (len(DAYS), 6))
    a = walk_forward(x, DAYS, date(2023, 1, 1), 5)
    for f in a.folds:
        y = x.copy()
        y[f.train_end :] = np.random.default_rng(2).normal(3, 1, y[f.train_end :].shape)
        b = walk_forward(y, DAYS, date(2023, 1, 1), 5)
        assert next(g for g in b.folds if g.name == f.name).chosen == f.chosen


def test_nothing_is_traded_when_everything_lost_before():
    x = np.random.default_rng(1).normal(-1, 0.5, (len(DAYS), 3))
    w = walk_forward(x, DAYS, date(2023, 1, 1), 5)
    assert w.final is None and w.used == [] and not w.join(x).any()


def test_too_little_past_is_refused():
    with pytest.raises(InvalidRun, match="to choose from"):
        walk_forward(np.ones((len(DAYS), 1)), DAYS, date(2022, 2, 1), 5)


def test_years_from_blocks_keep_neighbouring_days_together():
    o = year_orders(100, 10, 25, 50, 3)
    assert o.shape == (50, 250) and o.max() < 100
    assert ((np.diff(o.reshape(50, 25, 10), axis=2) % 100) == 1).all()
    assert (year_orders(100, 10, 25, 50, 3) == o).all()


def test_the_chance_of_loss_tells_working_rules_from_worthless_ones():
    rng = np.random.default_rng(4)
    noise = overfit(rng.normal(0, 1, (960, 12)), 10)
    works = overfit(rng.normal(0.15, 1, (960, 12)), 10)
    one = overfit(rng.normal(0, 1, (960, 12)) + np.r_[0.15, np.zeros(11)], 10)
    assert noise and works and one
    assert noise.probability > 0.2 and works.loses < 0.05 and one.probability < 0.15 and one.differs == 12


def test_the_source_names_no_other_seed():
    assert "default_rng(seed)" in (__import__("pathlib").Path(bl.__file__).read_text(encoding="utf-8"))


def test_no_result_is_certain():
    """The best that 999 draws can say is one in a thousand, never zero."""
    x = 1.0 + np.random.default_rng(5).normal(0, 0.1, 400)
    got = luck(x, None, 0, 10, 999, 1)
    assert got.alone == got.corrected == pytest.approx(1 / 1000)


def test_all_columns_at_once_equal_one_after_the_other():
    rng = np.random.default_rng(8)
    x = rng.normal(0, 1, (400, 7)) + np.array([0.15, 0, -0.4, 0.08, 0.02, -0.1, 0.12])
    inside, alone, best = luck_of_all(x, 10, 1500, 3)
    assert not inside.all() and inside.any()
    for k in range(7):
        one = luck(x[:, k], np.delete(x, k, axis=1), 0, 10, 1500, 3)
        assert (alone[k], best[k]) == pytest.approx((one.alone, one.corrected), abs=1e-12)
        assert bool(inside[k]) == (one.t >= -2)
