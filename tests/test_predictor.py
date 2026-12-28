"""The predictor: learns only from the past, finds a planted pattern, and gets no better treatment than any other rule."""

from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from truthchecker.app.trained import TIMES, Trained, everything
from truthchecker.core.errors import ConfigError
from truthchecker.core.sessions import Calendar
from truthchecker.data.dataset import Dataset, load_plan
from truthchecker.data.markets import Planted, invent
from truthchecker.research.bench import Bench
from truthchecker.research.experiment import Experiment
from truthchecker.research.leak import check_no_look_ahead
from truthchecker.research.predictor import Predicted, _line, load_predictor
from truthchecker.research.registry import Registry
from truthchecker.research.thresholds import load_thresholds
from truthchecker.rules.series import TableSeries
from truthchecker.rules.spec import shipped
from truthchecker.trading.charges import load_charges
from truthchecker.trading.fills import load_fills

FINE: dict[str, Any] = {"coverage": {"share": 1.0}, "stock_list_status": "VERIFIED", "problems": []}


@pytest.fixture(scope="module")
def bench(calendar: Calendar, config: Path) -> Bench:
    """The breakout works on stocks that start with a jump of more than 0.3% only. The rules do not know that, the facts tell it."""

    def where(lively: Any, days: tuple[date, ...]) -> Any:
        return np.asarray(lively > np.median(lively))

    t = invent(tuple(calendar.full_days(date(2022, 1, 3), date(2024, 6, 28))), 8, seed=41, planted=Planted(70, where=where))
    return Bench(
        Dataset("Dtest", FINE, t, load_plan(config / "research.yaml")),
        load_charges(config, "zerodha"),
        load_fills(config / "fills.yaml"),
    )


def predictor(bench: Bench, config: Path, *names: str, **changed: Any) -> Predicted:
    settings = replace(load_predictor(config / "predictor.yaml"), least_signals=300, **changed)
    bases = {k: shipped()[k] for k in names or ("opening_breakout", "morning_momentum")}
    return Predicted(bases, settings, bench.charges, bench.fills, bench.limits.per_stock, bench.flat_bar)


def test_a_planted_pattern_is_found(bench: Bench, config: Path):
    p = predictor(bench, config)
    whole, _, brought = p._prepared(bench.series, bench.allowed)
    for model in (0.0, 1.0):
        chosen, dropped = p.signals(bench.series, {"model": model, "margin_bps": 0.0}, bench.allowed)
        assert 0 < len(chosen) < len(whole) and dropped["not promising"] == len(whole) - len(chosen)
        first = next(j for j, d in enumerate(bench.t.days) if d >= date(2023, 1, 1))
        assert chosen.day.min() >= first
        mine = {
            (int(a), int(b), int(c), int(d)) for a, b, c, d in zip(chosen.stock, chosen.day, chosen.bar, chosen.side, strict=True)
        }
        picked = np.array(
            [
                (int(a), int(b), int(c), int(d)) in mine
                for a, b, c, d in zip(whole.stock, whole.day, whole.bar, whole.side, strict=True)
            ]
        )
        later = whole.day >= first
        assert np.nanmean(brought[picked]) > np.nanmean(brought[later & ~picked]) + 5


def test_it_never_learns_from_the_quarter_it_trades(bench: Bench, config: Path):
    p = predictor(bench, config)
    compared = check_no_look_ahead(
        lambda t: p.signals(TableSeries(t), {"model": 1.0, "margin_bps": 0.0}, bench.tradable(t))[0],
        bench.t,
        bench.start + 300,
        5,
    )
    assert compared > 0


def test_it_is_an_experiment_like_any_other(bench: Bench, config: Path, tmp_path: Path):
    p = predictor(bench, config, "opening_breakout")
    th = load_thresholds(config / "verdict.yaml")
    th = replace(th, test=replace(th.test, draws=999), drawdown=replace(th.drawdown, paths=300))
    x = Experiment(p, bench, Registry(tmp_path / "r.db", demo=True), th, tmp_path)
    body = x.run(date(2026, 12, 28))
    assert len(x.ids) == 4 == len(set(x.ids)) and body["evidence"]["tried"] == 4
    assert body["look_ahead"]["decisions_compared"] >= 0 and body["judgement"]["verdict"] in ("REJECTED", "INCONCLUSIVE")


def test_ridge_regression_by_hand():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4000, 3))
    y = 2 + x @ np.array([1.0, -2.0, 0.0]) + rng.normal(0, 0.1, 4000)
    guess = _line(x, y, 1e-6)
    z = np.array([[0.5, 0.5, 0.5], [np.nan, 0, 0]])
    np.testing.assert_allclose(guess(z), [2 + 0.5 - 1, 2], atol=0.05)
    assert abs(_line(x, y, 1e9)(z)[0] - y.mean()) < 0.01  # a strong penalty leaves only the average


def test_settings_are_checked(config: Path, tmp_path: Path):
    text = (config / "predictor.yaml").read_text(encoding="utf-8")
    for old, new in (("[line, trees]", "[line, magic]"), ("version: 1", "version: 2")):
        (tmp_path / "p.yaml").write_text(text.replace(old, new), encoding="utf-8")
        with pytest.raises(ConfigError):
            load_predictor(tmp_path / "p.yaml")


def test_the_model_trained_on_prices_alone(bench: Bench, config: Path):
    """It learns from the past only, finds what is planted in this market, and makes the most promising trade first."""
    settings = load_predictor(config / "trained.yaml")
    assert len(settings.models) * len(settings.margins_bps) == 4 and len(everything()) == 2 * len(TIMES)
    m = Trained(settings, bench.charges, bench.fills, bench.limits.per_stock, bench.flat_bar)
    whole, facts, brought = m._prepared(bench.series, bench.allowed)
    assert set(whole.bar.tolist()) == {5, 26} and np.isfinite(brought).mean() > 0.9
    for k, model in enumerate(settings.models):
        expected = m.expect(bench.t, whole, facts, brought, model)
        got, left = m.signals(bench.series, {"model": float(k), "margin_bps": 0.0}, bench.allowed)
        assert 0 < len(got) == int((expected > 0).sum()) and left["not promising"] == len(whole) - len(got)
        np.testing.assert_array_equal(got.rank, expected[expected > 0])
        later = np.isfinite(expected)
        assert bench.t.days[int(whole.day[later].min())] >= settings.first_test
        assert np.nanmean(brought[later & (expected > 0)]) > np.nanmean(brought[later & (expected <= 0)])
    changed = np.where(whole.day >= np.quantile(whole.day, 0.9), 1e4, brought)  # the future becomes splendid
    before = whole.day < np.quantile(whole.day, 0.9)
    old, new = (m.expect(bench.t, whole, facts, b, "line") for b in (brought, changed))
    np.testing.assert_array_equal(old[before], new[before])
