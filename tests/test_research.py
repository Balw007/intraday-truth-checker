"""Whole experiments on invented prices in which the truth is known: from the plan to the verdict and through the one opening."""

from __future__ import annotations

import csv
import io
import math
from collections import defaultdict
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from truthchecker.core.errors import DataError, HoldoutLocked, RegistryBroken, TruthError
from truthchecker.core.hashing import digest
from truthchecker.core.sessions import Calendar
from truthchecker.data.dataset import Dataset, Gate, Locked, load_plan
from truthchecker.data.markets import Planted, invent
from truthchecker.data.raw import Bools
from truthchecker.data.tables import Tables
from truthchecker.evidence.blocks import luck
from truthchecker.research import holdout
from truthchecker.research.bench import DOUBLE, FAVOURABLE, Bench, conditions
from truthchecker.research.calibrate import NOBODY, RandomRule, _Alone
from truthchecker.research.control import PlainExposure
from truthchecker.research.experiment import Experiment, Now, judge_again, luck_now, points_now, software
from truthchecker.research.holdout import Standing, open_holdout, standing
from truthchecker.research.judge import INCONCLUSIVE, REJECTED, WORTH, Judgement
from truthchecker.research.registry import Opening, Registry, stored
from truthchecker.research.thresholds import Thresholds, load_thresholds
from truthchecker.rules.series import TableSeries
from truthchecker.rules.spec import Strategy, shipped
from truthchecker.trading.charges import load_charges
from truthchecker.trading.engine import Signals
from truthchecker.trading.fills import load_fills

USUAL_TERMS = conditions(load_fills(Path("config/fills.yaml")), load_plan(Path("config/research.yaml")))
TODAY = date(2026, 12, 28)
FINE: dict[str, Any] = {"coverage": {"share": 1.0}, "stock_list_status": "VERIFIED", "problems": []}
World = Callable[..., Bench]


@pytest.fixture(scope="module")
def th(config: Path) -> Thresholds:
    t = load_thresholds(config / "verdict.yaml")
    return replace(t, test=replace(t.test, draws=1999), drawdown=replace(t.drawdown, paths=1000))


def bench_of(
    t: Tables,
    config: Path,
    broker: str = "zerodha",
    manifest: dict[str, Any] = FINE,
    name: str = "Dtest",
    period: str = "development",
) -> Bench:
    data = Dataset(name, manifest, t, load_plan(config / "research.yaml"))
    return Bench(data, load_charges(config, broker), load_fills(config / "fills.yaml"), period)


@pytest.fixture(scope="module")
def planted(calendar: Calendar, config: Path) -> Bench:
    """Ten stocks, 2022 to 2025. After a stock leaves its opening range it drifts on by 0.35% within the hour."""
    days = tuple(calendar.full_days(date(2022, 1, 3), date(2025, 12, 31)))
    return bench_of(invent(days, 10, seed=2, planted=Planted(35)), config)


@pytest.fixture(scope="module")
def nothing(calendar: Calendar, config: Path) -> Bench:
    return bench_of(invent(tuple(calendar.full_days(date(2022, 1, 3), date(2025, 12, 31))), 10, seed=4), config)


@pytest.fixture
def registry(tmp_path: Path) -> Registry:
    return Registry(tmp_path / "r.db", tmp_path / "copy" / "r.jsonl", demo=True)


@pytest.fixture(scope="module")
def found(planted: Bench, th: Thresholds, tmp_path_factory: pytest.TempPathFactory) -> tuple[Experiment, dict[str, Any]]:
    folder = tmp_path_factory.mktemp("found")
    x = Experiment(shipped()["opening_breakout"], planted, Registry(folder / "r.db", demo=True), th, folder / "results")
    return x, x.run(TODAY)


def failed(body: dict[str, Any]) -> set[str]:
    return {c["id"] for c in body["judgement"]["checks"] if not c["passed"]}


# --- the two plain cases ---------------------------------------------------------------------------------------------


def test_a_planted_effect_becomes_a_candidate(found: tuple[Experiment, dict[str, Any]]):
    _, body = found
    j = body["judgement"]
    assert (j["verdict"], j["stage"], failed(body)) == (INCONCLUSIVE, "candidate", set())
    assert body["for_information"]["deflated_sharpe"] > 0.99


def test_nothing_is_found_where_nothing_is(nothing: Bench, registry: Registry, th: Thresholds, tmp_path: Path):
    x = Experiment(shipped()["opening_breakout"], nothing, registry, th, tmp_path)
    body = x.run(TODAY)
    assert body["judgement"]["verdict"] == REJECTED and "luck" in failed(body)
    assert (
        abs(body["in_hindsight"]["trades"]["before_costs_bps"]) < 2.5
    )  # on 9,000 trades: no built-in profit or loss before costs


# --- the numbers in the verdict are the numbers of the trades --------------------------------------------------------


def test_the_evidence_follows_from_the_list_of_trades(found: tuple[Experiment, dict[str, Any]], th: Thresholds):
    """Worked out again from the spreadsheet alone, with plain Python."""
    x, body = found
    text = (x.results / x.id / "trades_walk_forward.csv").read_text(encoding="utf-8-sig")
    rows = list(csv.DictReader(io.StringIO(text)))
    e, capital = body["evidence"], x.bench.capital
    sessions = [d.isoformat() for d in x.bench.days if d >= date(2023, 1, 1)]
    by_day: dict[str, float] = dict.fromkeys(sessions, 0.0)
    value, by_stock, by_year, by_month = (
        0.0,
        defaultdict(float),
        defaultdict(float),
        dict.fromkeys(sorted({s[:7] for s in sessions}), 0.0),
    )
    for r in rows:
        net = float(r["net"])
        by_day[r["date"]] += net
        by_stock[r["stock"]] += net
        by_year[r["date"][:4]] += net
        by_month[r["date"][:7]] += net
        value += float(r["entry price"]) * int(r["shares"])
        parts = (
            float(r["result before costs"])
            - float(r["slippage"])
            - sum(float(r[k]) for k in ("brokerage", "stt", "exchange", "sebi", "stamp", "gst"))
        )
        assert net == pytest.approx(parts, abs=0.06)
    total, n = sum(by_day.values()), len(sessions)
    assert body["measures"]["orders_of_service"] == 1 and len(rows) == body["measures"]["trades"]["trades"] > 4000
    assert e["walk_mean"] == pytest.approx(total / n / capital, rel=1e-3)
    assert body["measures"]["trades"]["net"] == pytest.approx(total, abs=30)
    best = sorted(by_day.values())[-8:]  # 1% of 739 days, rounded up
    assert e["without_best_days"] == pytest.approx((total - sum(best)) / capital, rel=1e-3)
    assert e["left_without_best_stock"] == pytest.approx((total - max(by_stock.values())) / total, rel=1e-3)
    assert e["without_best_year"] == pytest.approx((total - max(by_year.values())) / capital, rel=1e-3)
    assert e["months"] == pytest.approx(sum(v > 0 for v in by_month.values()) / 36)
    assert e["after_gap"] == pytest.approx((total - n / 250 * 0.05 * value / n) / n / capital, rel=1e-3)
    assert e["walk_luck"] == luck(np.array(body["walk_series"]) / 1e7, None, 0, 10, th.test.draws, th.test.seed).alone
    assert e["worst_order_mean"] == pytest.approx(e["walk_mean"], rel=1e-3)
    assert body["measures"]["trades"]["win_rate"] == pytest.approx(sum(float(r["net"]) > 0 for r in rows) / len(rows))


def test_the_walk_uses_the_choice_of_each_quarter(found: tuple[Experiment, dict[str, Any]]):
    x, body = found
    series = {k: np.array(v) for k, v in body["series"].items()}
    days = [d.isoformat() for d in x.bench.days]
    joined = np.concatenate([series[q["id"]][days.index(q["from"]) : days.index(q["to"]) + 1] for q in body["walk"]])
    np.testing.assert_array_equal(joined, body["walk_series"])
    assert len(body["walk"]) == 12 and body["walk"][0]["quarter"] == "2023 Q1"
    for q in body["walk"]:
        assert days.index(q["from"]) - days.index(q["chosen_on_days_before"]) == 5


class Changing(RandomRule):
    """Two settings. One foresees prices until the end of June 2023, the other from July on."""

    def variants(self) -> list[dict[str, float]]:
        return [{"late": 0.0}, {"late": 1.0}]

    def signals(
        self, s: TableSeries, values: Mapping[str, float] | None, allowed: Bools | None
    ) -> tuple[Signals, dict[str, int]]:
        split = next(j for j, d in enumerate(s.t.days) if d >= date(2023, 7, 1))
        blind, _ = RandomRule(self.seed, 0.0).signals(s, None, allowed)
        seeing, _ = RandomRule(self.seed, 0.9).signals(s, None, allowed)
        late = bool((values or {})["late"])
        sees = (seeing.day >= split) == late  # both have the same entries, only the side differs
        return replace(seeing, side=np.where(sees, seeing.side, blind.side)), {}


def test_the_checks_look_at_what_was_chosen_beforehand(nothing: Bench, th: Thresholds):
    """The setting of 2022 fails from July 2023 on, and the walk pays for that until it changes. In hindsight nobody would have."""
    x = _Alone(Changing(5), nothing, NOBODY, th, Path())  # type: ignore[arg-type]
    body = x._work(TODAY)
    used = {w["id"] for w in body["walk"]}
    assert used == set(x.ids)
    days = {d.isoformat(): k for k, d in enumerate(nothing.days)}
    joined = np.concatenate([np.array(body["series"][w["id"]][days[w["from"]] : days[w["to"]] + 1]) for w in body["walk"]]) * 1e-7
    np.testing.assert_allclose(np.array(body["walk_series"]) * 1e-7, joined, atol=1e-9)
    e, best = body["evidence"], np.array(body["series"][body["final"]["id"]]) * 1e-7
    assert e["walk_mean"] == pytest.approx(joined.mean()) and abs(joined.mean() - best[-len(joined) :].mean()) > 1e-4
    assert e["without_best_days"] == pytest.approx(joined.sum() - np.sort(joined)[-math.ceil(len(joined) / 100) :].sum())
    assert e["months"] == pytest.approx(np.mean([joined[at].sum() > 0 for at in months_of(nothing.days[-len(joined) :])]))


def months_of(days: tuple[date, ...]) -> list[list[int]]:
    out: dict[tuple[int, int], list[int]] = defaultdict(list)
    for k, d in enumerate(days):
        out[d.year, d.month].append(k)
    return list(out.values())


def test_dearer_orders_and_plain_exposure_reach_the_verdict(
    planted: Bench, found: tuple[Experiment, dict[str, Any]], monkeypatch: pytest.MonkeyPatch
):
    x, body = found
    walk = np.array(body["walk_series"]) / 1e7
    assert 0 < body["evidence"]["stress_mean"] < walk.mean()
    k = x.ids.index(body["final"]["id"])
    normal, dear, cheap = (x.outcome(k, kind) for kind in ("normal", DOUBLE, FAVOURABLE))
    slip = sum(b.slippage.sum() for b in normal.books)
    assert sum(b.slippage.sum() for b in dear.books) == pytest.approx(2 * slip, rel=0.12) and cheap.net.mean() > normal.net.mean()


def test_the_walk_uses_the_setting_chosen_for_each_quarter(planted: Bench, registry: Registry, th: Thresholds, tmp_path: Path):
    x = Experiment(shipped()["ema_trend"], planted, registry, th, tmp_path)
    body = x.run(TODAY)
    at = {d.isoformat(): k for k, d in enumerate(planted.days)}
    parts = [body["series"][q["id"]][at[q["from"]] : at[q["to"]] + 1] if q["id"] else [0] * (at[q["to"]] + 1 - at[q["from"]])
             for q in body["walk"]]  # fmt: skip
    assert body["walk_series"] == [v for p in parts for v in p] and len(parts) == 12
    assert body["evidence"]["walk_mean"] == pytest.approx(np.mean(body["walk_series"]) * 1e-7)
    assert body["walk_series"] != body["series"][body["final"]["id"]][-len(body["walk_series"]) :]


def test_plain_holding_takes_the_side_and_the_profit_it_explains(
    planted: Bench, registry: Registry, th: Thresholds, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    held = PlainExposure(planted.t, planted.allowed)
    b = Experiment(shipped()["opening_breakout"], planted, registry, th, tmp_path).outcome(0).books[0]
    n = len(planted.t.days)
    hand = np.zeros(n)
    for k in range(len(b)):
        hand[b.day[k]] += b.side[k] * b.value[k] * held.moves(int(b.stock[k]))[b.entry_bar[k], b.exit_bar[k]]
    np.testing.assert_allclose(held.expected(b, n), hand, atol=1e-6)
    assert {1, -1} == set(b.side.tolist())
    # If plain holding had earned all of it, nothing would be left for the rule.
    monkeypatch.setattr(PlainExposure, "expected", lambda self, b, days: b.per_day(b.net, days))
    body = Experiment(shipped()["opening_breakout"], planted, registry, th, tmp_path).run(TODAY)
    assert failed(body) == {"control"} and body["evidence"]["control_luck"] > 0.5


# --- what stands around the numbers ----------------------------------------------------------------------------------


@pytest.mark.parametrize("change, words", [
    ({"broker": "unknown"}, "broker is not known"),
    ({"manifest": {**FINE, "coverage": {"share": 0.94}}}, "94% of the index"),
    ({"manifest": {**FINE, "stock_list_status": "SECONDARY"}}, "not confirmed"),
    ({"late": None}, "not measured"),
])  # fmt: skip
def test_conditions_that_are_not_confirmed(
    planted: Bench, config: Path, registry: Registry, th: Thresholds, tmp_path: Path, change: dict[str, Any], words: str
):
    t = replace(planted.t, late=None) if "late" in change else planted.t
    b = bench_of(t, config, **{k: v for k, v in change.items() if k != "late"})
    x = Experiment(shipped()["opening_breakout"], b, registry, th, tmp_path)
    points = [*b.charges.open_points(b.days[-1], TODAY), *x.lasting_points()]
    assert len(points) == 1 and words in points[0]


def test_the_count_of_tries_never_goes_down(registry: Registry, th: Thresholds):
    """The same rule on two sets of prices, then the calendar is corrected, so that both are about other sessions."""
    for k in (1, 2):
        registry.plan(f"E{k}", {"strategy": {"logic": "x"}, "variants": [{"id": f"v{k}", "values": {"a": 1}}]})
        registry.result(f"E{k}", {"calendar": "old", "series": {f"v{k}": [k] * 400}})
    old, new = registry.tried("old", th), registry.tried("new", th)
    assert (len(old.ids), old.by_number, len(new.ids), new.by_number) == (2, 0, 0, 2) and registry.number_of_tries() == 2


def test_other_tries_make_the_same_result_less_convincing(
    found: tuple[Experiment, dict[str, Any]], th: Thresholds, config: Path, tmp_path: Path
):
    """The registry reaches the verdict: tries with a daily result through the maximum, lost ones by number."""
    _x, body = found
    weak = {
        **body,
        "series": {
            k: (np.array(v) / 30 + np.random.default_rng(3).normal(0, 9e3, len(v))).astype(int).tolist()
            for k, v in body["series"].items()
        },
    }

    def again(r: Registry) -> Judgement:
        return judge_again(weak, Now(r, th, load_charges(config, "zerodha"), TODAY, USUAL_TERMS))[0]

    alone = again(Registry(tmp_path / "a.db", demo=True))
    first = next(c for c in alone.checks if c.id == "luck")
    assert first.passed
    r = Registry(tmp_path / "b.db", demo=True)
    rng = np.random.default_rng(5)
    r.plan("Eother", {"variants": [{"id": f"v{k}", "values": {}} for k in range(40)]})
    r.result("Eother", {"calendar": body["calendar"], "series": {f"v{k}": stored(rng.normal(0, 1e-3, 966)) for k in range(40)}})
    assert not next(c for c in again(r).checks if c.id == "luck").passed
    r = Registry(tmp_path / "c.db", demo=True)
    r.mark_seen(["old"], 60, "tried before the record began")
    assert not next(c for c in again(r).checks if c.id == "luck").passed


def test_a_new_experiment_is_judged_among_everything_tried(planted: Bench, registry: Registry, th: Thresholds, tmp_path: Path):
    """Another idea with a strong result and one without any stand on record. The verdict of a new one allows for both."""
    strong = np.random.default_rng(3).normal(1.2e-3, 3e-3, len(planted.days))
    registry.plan("Eother", {"variants": [{"id": "v0", "values": {}}, {"id": "v1", "values": {}}]})
    registry.result("Eother", {"calendar": planted.calendar, "series": {"v0": stored(strong)}, "strategy": {"id": "other"}})
    x = Experiment(shipped()["opening_breakout"], planted, registry, th, tmp_path)
    body = x.run(TODAY)
    series = {k: np.asarray(v, float) * 1e-7 for k, v in body["series"].items()}
    best = body["final"]["id"]
    others = np.column_stack([*(v for k, v in series.items() if k != best), np.asarray(stored(strong), float) * 1e-7])
    t = th.test
    expected = luck(series[best], others, 1, t.block_days, t.draws, t.seed, t.leave_out_below)
    assert body["evidence"]["luck"] == expected.corrected > expected.alone == body["final"]["luck"]["alone"]
    assert body["evidence"]["tried"] == len(series) + 2


def test_the_quick_way_to_judge_many_tests_gives_the_same(planted: Bench, registry: Registry, th: Thresholds, tmp_path: Path):
    rows = [Experiment(shipped()[k], planted, registry, th, tmp_path).run(TODAY) for k in ("opening_breakout", "ema_trend")]
    now, t = Now(registry, th, planted.charges, TODAY, USUAL_TERMS), th.test
    for body in rows:
        final = body["final"]["id"]
        tried = registry.tried(body["calendar"], th, {final: body["series"][final]})
        x = np.asarray(body["series"][final], float) * 1e-7
        slow = luck(x, tried.series, tried.by_number, t.block_days, t.draws, t.seed, t.leave_out_below)
        assert slow.t == pytest.approx(luck_now(body, now).t) and replace(slow, t=0) == replace(luck_now(body, now), t=0)


def test_an_older_program_means_check_again(
    found: tuple[Experiment, dict[str, Any]], registry: Registry, th: Thresholds, config: Path
):
    _, body = found
    now = Now(registry, th, load_charges(config, "zerodha"), TODAY, USUAL_TERMS)
    assert judge_again(body, now)[1] is False
    assert judge_again({**body, "software": {**body["software"], "code": "other"}}, now)[1] is True
    assert judge_again(body, replace(now, th=replace(th, smallest_edge_bps=4.0)))[1] is True
    cheaper = conditions(replace(load_fills(config / "fills.yaml"), market_factor=0.0), load_plan(config / "research.yaml"))
    assert judge_again(body, replace(now, conditions=cheaper))[1] is True


def test_what_is_open_is_asked_on_the_day_the_verdict_is_shown(
    found: tuple[Experiment, dict[str, Any]], registry: Registry, th: Thresholds, config: Path
):
    """Rates grow old, and the owner may name a broker after the test, or another one."""
    _, body = found
    zerodha = load_charges(config, "zerodha")
    now = Now(registry, th, zerodha, TODAY, USUAL_TERMS)
    assert body["judgement"]["stage"] == "candidate" and not body["judgement"]["open_points"]
    assert points_now(body, now) == [] and judge_again(body, now)[0].open_points == ()
    late = points_now(body, replace(now, today=date(2027, 7, 15)))
    assert len(late) == 6 and all("checked again by" in x for x in late)
    assert judge_again(body, replace(now, today=date(2027, 7, 15)))[0].open_points == tuple(late)
    [other] = points_now(body, replace(now, charges=load_charges(config, "kotakneo")))
    assert "charges of Zerodha" in other and "test it again" in other
    # The cheapest plan was used while the broker was unknown. Naming exactly this one needs no new test.
    unknown = load_charges(config)
    same = {**body, "charged": {**body["charged"], "numbers": digest(unknown.numbers(date(2025, 12, 31)))[:16]}}
    [open_] = points_now(same, replace(now, charges=unknown))
    assert "broker is not known" in open_
    name = next(k for k, p in unknown.plans.items() if p == unknown.plan)
    assert points_now(same, replace(now, charges=load_charges(config, name))) == []


def test_the_order_of_service_is_averaged(planted: Bench, config: Path, registry: Registry, th: Thresholds, tmp_path: Path):
    """With money for two positions chance decides who is served. Five orders are traded, and all of them count."""
    plan = replace(planted.plan, account=replace(planted.plan.account, max_positions=2))
    b = Bench(replace(planted.data, plan=plan), planted.charges, planted.fills)
    x = Experiment(shipped()["morning_momentum"], b, registry, th, tmp_path)
    r = x.outcome(0)
    assert len(r.books) == 5 and len(r.by_order) == 5 and len({float(k) for k in r.by_order.sum(axis=1)}) == 5
    np.testing.assert_allclose(r.net, r.by_order.mean(axis=0))
    assert r.most_used <= 1 and x.id != Experiment(shipped()["morning_momentum"], planted, registry, th, tmp_path).id


# --- the record ------------------------------------------------------------------------------------------------------


def test_the_same_experiment_gives_the_same_numbers(
    found: tuple[Experiment, dict[str, Any]], planted: Bench, th: Thresholds, tmp_path: Path
):
    x, body = found
    again = Experiment(shipped()["opening_breakout"], planted, x.registry, th, tmp_path)
    assert again.id == x.id and again.run(TODAY) == body  # taken from the record
    rows = x.registry.chain.counts()
    redone = Experiment(shipped()["opening_breakout"], planted, x.registry, th, tmp_path).run(TODAY, again=True)
    assert redone["series"] == body["series"] and redone["evidence"] == body["evidence"] and redone["files"] == body["files"]
    assert x.registry.chain.rows("repeated")[-1].body["same"] is True
    assert x.registry.chain.counts()["plan"] == rows["plan"] + 1  # planned again, but its settings are counted once
    assert x.registry.tried(planted.calendar, th).count == 2


def test_a_run_that_breaks_off_still_counts(
    nothing: Bench, registry: Registry, th: Thresholds, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    x = Experiment(shipped()["morning_momentum"], nothing, registry, th, tmp_path)

    def broken(*a: object) -> None:
        raise RuntimeError("no more memory")

    monkeypatch.setattr(x, "_evidence", broken)
    with pytest.raises(RuntimeError):
        x.run(TODAY)
    assert [e["state"] for e in registry.experiments()] == ["failed"] and "no more memory" in registry.experiments()[0]["error"]
    assert registry.tried(nothing.calendar, th).by_number == 2
    monkeypatch.undo()
    x.run(TODAY)
    assert registry.chain.counts()["plan"] == 1 and registry.experiments()[0]["state"] == "done"
    left = registry.tried(nothing.calendar, th)
    assert left.count == 2 and left.by_number == 0


def test_a_result_needs_a_plan(registry: Registry):
    with pytest.raises(RegistryBroken):
        registry.result("Enever", {"series": {}})
    with pytest.raises(TruthError):
        stored(np.array([0.1, np.nan]))


def test_invented_and_real_experiments_are_never_mixed(tmp_path: Path):
    Registry(tmp_path / "r.db", demo=True).close()
    with pytest.raises(TruthError):
        Registry(tmp_path / "r.db", demo=False)


def test_the_plan_holds_what_is_needed_to_do_it_again(found: tuple[Experiment, dict[str, Any]]):
    x, _ = found
    p = x.registry.plan_of(x.id)
    assert p is not None
    assert Strategy(p.body["strategy"]["text"]).logic == x.strategy.logic
    assert p.body["dataset"] == "Dtest" and p.body["broker"] == "zerodha" and p.body["software"] == software()
    assert p.body["seed"] == 20261227 and p.body["sessions"] == ["2022-02-01", "2025-12-31", 966]


# --- the one opening -------------------------------------------------------------------------------------------------


class Invented:
    """Stands for the folder of datasets. It asks the gate like the real one does."""

    def __init__(self, whole: Tables, config: Path):
        self.whole, self.config, self.asked, self.whole_files = whole, config, 0, True

    def verify(self, dataset_id: str, needs: str = "development") -> None:
        if not self.whole_files:
            raise DataError("holdout prices are damaged")

    def load(self, dataset_id: str, period: str = "development", gate: Gate | None = None) -> Dataset:
        (gate or Locked()).admit(dataset_id)
        self.asked += 1
        return Dataset(dataset_id, FINE, self.whole, load_plan(self.config / "research.yaml"))


@pytest.fixture(scope="module")
def five_years(calendar: Calendar) -> Tables:
    return invent(tuple(calendar.full_days(date(2022, 1, 3), date(2026, 12, 24))), 10, seed=6, planted=Planted(35))


def test_the_holdout_opens_once(
    five_years: Tables, config: Path, registry: Registry, th: Thresholds, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    b = bench_of(five_years.span(0, 986), config)
    strategies = {k: shipped()[k] for k in ("opening_breakout", "afternoon_trend")}
    runs = {k: Experiment(s, b, registry, th, tmp_path) for k, s in strategies.items()}
    book = {runs[k].id: s for k, s in strategies.items()}
    good, old = runs["opening_breakout"].id, runs["afternoon_trend"].id
    sets, fills, now = (
        Invented(five_years, config),
        load_fills(config / "fills.yaml"),
        Now(registry, th, b.charges, TODAY, USUAL_TERMS),
    )

    def opening(names: list[str], when: Now = now) -> dict[str, Any]:
        return open_holdout(when, names, book, sets, fills)  # type: ignore[arg-type]

    # Nothing is opened for a rule without a result, before the known rules are on record, or for one that is known itself.
    assert "no finished experiment" in standing(now, good).why
    body = runs["opening_breakout"].run(TODAY)
    assert body["judgement"]["stage"] == "candidate"
    registry.mark_seen(["afternoon_trend"], 1, "its results on 2026 were known")
    assert "run these first" in standing(now, good).why
    runs["afternoon_trend"].run(TODAY)
    assert "seen before" in standing(now, old).why
    s = standing(now, good)
    assert s.closest == "afternoon_trend"
    tight = replace(th, holdout=replace(th.holdout, related_above=abs(s.related) / 2))
    assert "move with those of" in standing(replace(now, th=tight), good).why
    late = replace(now, today=date(2027, 7, 15))
    assert "checked again" in standing(late, good).why  # rates that nobody has looked at for too long
    with pytest.raises(HoldoutLocked, match="checked again"):
        opening([good], late)
    for names in ([], [good, good], [good, old], [good, old, "a", "b"]):
        with pytest.raises(HoldoutLocked):
            opening(names)
    assert registry.opening() is None and sets.asked == 0
    assert s.may, s.why

    # Rules that are opened together share the 5%: a chance of 3% is enough for one rule, but not for one of two.
    (tmp_path / "two.db").write_bytes((tmp_path / "r.db").read_bytes())
    two = replace(now, registry=Registry(tmp_path / "two.db", demo=True))
    with monkeypatch.context() as m:
        m.setattr(holdout, "standing", lambda now, e: Standing(e, "", True, "", "", 0.0))
        m.setattr(holdout, "luck", lambda *a, **k: SimpleNamespace(alone=0.03))
        both = opening([good, old], two)["rules"]
    assert set(both) == {good, old} and not both[good]["passes"] and not both[old]["passes"]

    # Damaged prices are noticed before the only opening is spent on them.
    sets.whole_files = False
    with pytest.raises(DataError):
        opening([good])
    assert registry.opening() is None
    sets.whole_files = True

    # The machine stops after the opening went on record. The same opening can be finished, another one cannot.
    with monkeypatch.context() as m:
        m.setattr(Bench, "trade", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("power cut")))
        with pytest.raises(RuntimeError):
            opening([good])
    assert registry.opening() is not None and not registry.chain.rows("holdout result")
    with pytest.raises(HoldoutLocked, match="spent"):
        opening([old])
    row = registry.opening()
    assert row is not None
    with pytest.raises(HoldoutLocked, match="not for Dother"):
        Opening(registry, row).admit("Dother")
    for changed in (late, replace(now, charges=load_charges(config, "kotakneo"))):
        with pytest.raises(HoldoutLocked, match="broke off; it can be finished when"):
            opening([good], changed)
    result = opening([good])
    rule = result["rules"][good]
    assert rule["judgement"]["verdict"] == WORTH and rule["passes"] and result["sessions"] == ["2026-01-01", "2026-12-24", 242]
    assert len(rule["series"]) == 242 and rule["luck"] <= 0.05

    # Now it is spent, for this rule and every other one.
    for names in ([good], [old]):
        with pytest.raises(HoldoutLocked):
            opening(names)
    assert "opened before" in standing(now, good).why
    registry.chain.verify()


def test_the_record_itself_refuses_a_second_opening(registry: Registry):
    """Also for a program that forgets to ask first."""
    registry.open_holdout({"experiments": ["Ea"], "dataset": "D1", "finals": {}})
    with pytest.raises(HoldoutLocked, match="spent"):
        registry.open_holdout({"experiments": ["Eb"], "dataset": "D1", "finals": {}})
    assert len(registry.chain.rows("holdout opened")) == 1


def test_an_invented_opening_is_not_accepted(registry: Registry, tmp_path: Path):
    other = Registry(tmp_path / "other.db", demo=True)
    row = other.open_holdout({"experiments": ["Ex"], "dataset": "D1", "finals": {}})
    with pytest.raises(HoldoutLocked, match="not on record"):
        Opening(registry, row).admit("D1")


def test_the_unseen_days_decide(
    five_years: Tables, calendar: Calendar, config: Path, registry: Registry, th: Thresholds, tmp_path: Path
):
    """The effect ends on 31 December 2025. The rule was a candidate; the unseen year ends its career."""
    days = five_years.days
    dead = invent(days, 10, seed=6, planted=Planted(35, where=lambda lively, d: np.array([k.year < 2026 for k in d])))
    np.testing.assert_array_equal(dead.close[:, :900], five_years.close[:, :900])
    x = Experiment(shipped()["opening_breakout"], bench_of(dead.span(0, 986), config), registry, th, tmp_path)
    assert x.run(TODAY)["judgement"]["stage"] == "candidate"
    now = Now(registry, th, x.bench.charges, TODAY, USUAL_TERMS)
    out = open_holdout(now, [x.id], {x.id: x.strategy}, Invented(dead, config), x.bench.fills)  # type: ignore[arg-type]
    assert out["rules"][x.id]["judgement"]["verdict"] == REJECTED and not out["rules"][x.id]["passes"]
