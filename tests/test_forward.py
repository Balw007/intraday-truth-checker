"""The test on future days: who may be named, when it starts and ends, and what it concludes."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from truthchecker.core.sessions import Calendar, load_calendar
from truthchecker.data.dataset import Dataset, load_plan
from truthchecker.data.markets import Planted, invent
from truthchecker.live import forward
from truthchecker.live.forward import NotNow
from truthchecker.live.record import Days
from truthchecker.live.today import FORWARD, OBSERVATION, Pretend
from truthchecker.research.bench import Bench, conditions
from truthchecker.research.experiment import Experiment, Now
from truthchecker.research.judge import INCONCLUSIVE, REJECTED, WORTH
from truthchecker.research.registry import Registry
from truthchecker.research.thresholds import Thresholds, load_thresholds
from truthchecker.rules.spec import shipped
from truthchecker.trading.charges import Charges, load_charges
from truthchecker.trading.fills import load_fills

USUAL_TERMS = conditions(load_fills(Path("config/fills.yaml")), load_plan(Path("config/research.yaml")))
TODAY = date(2026, 12, 28)
TERMS: dict[str, Any] = {"broker": "zerodha", "limits": {"capital": 500_000}}
FINE: dict[str, Any] = {"coverage": {"share": 1.0}, "stock_list_status": "VERIFIED", "problems": []}


@pytest.fixture(scope="module")
def th(config: Path) -> Thresholds:
    t = load_thresholds(config / "verdict.yaml")
    return replace(t, test=replace(t.test, draws=1999), drawdown=replace(t.drawdown, paths=1000))


@pytest.fixture(scope="module")
def made(calendar: Calendar, config: Path, th: Thresholds, tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, str, str]:
    """A record with one rule that passed everything and one that did not. Both were seen on 2026."""
    folder = tmp_path_factory.mktemp("made")
    days = tuple(calendar.full_days(date(2022, 1, 3), date(2025, 12, 31)))
    data = Dataset("Dtest", FINE, invent(days, 10, seed=2, planted=Planted(35)), load_plan(config / "research.yaml"))
    b = Bench(data, load_charges(config, "zerodha"), load_fills(config / "fills.yaml"))
    r = Registry(folder / "r.db", demo=True)
    r.mark_seen(["opening_breakout", "afternoon_trend"], 0, "for the test")
    good, bad = (Experiment(shipped()[k], b, r, th, folder) for k in ("opening_breakout", "afternoon_trend"))
    assert good.run(TODAY)["judgement"]["stage"] == "candidate" and bad.run(TODAY)["judgement"]["stage"] != "candidate"
    r.close()
    return folder / "r.db", good.id, bad.id


@pytest.fixture
def registry(made: tuple[Path, str, str], tmp_path: Path) -> Registry:
    (tmp_path / "r.db").write_bytes(made[0].read_bytes())
    return Registry(tmp_path / "r.db", demo=True)


@pytest.fixture
def now(registry: Registry, th: Thresholds, config: Path) -> Now:
    return Now(registry, th, load_charges(config, "zerodha"), TODAY, USUAL_TERMS)


def fresh(c: Charges, until: date = date(2028, 12, 31)) -> Charges:
    """The same charges after somebody has looked at every rate again."""
    rates = {n: tuple(replace(e, check_by=until) for e in es) for n, es in c.rates.items()}
    plans = {k: replace(p, read_on=date(2027, 12, 31)) for k, p in c.plans.items()}
    return Charges(rates, plans, c.broker, plans[c.broker])


def follow(
    days: Days,
    whole: Sequence[date],
    experiments: Sequence[str],
    bps: float,
    seed: int = 0,
    without: int = 0,
    noise: float = 60,
    terms: dict[str, Any] = TERMS,
) -> None:
    """Pretend that the program followed these days: ten trades of about Rs 50,000 a day that bring `bps` on average after costs."""
    rng, zerodha = np.random.default_rng(seed), load_charges(Path("config"), "zerodha")
    accounts = [Pretend(e, "x", FORWARD, shipped()["opening_breakout"], {}) for e in experiments]
    for d in whole[: len(whole) - without]:
        trades = []
        for k, x in enumerate(rng.normal(bps, noise, 10) / 1e4 * 50_000):
            side = 1 if k % 2 else -1
            last = round(500 + side * (x + 46) / 100, 2)  # a round trip costs about Rs 46
            legs = (5_000_000, round(last * 100) * 100)[::side]
            net = side * (last - 500) * 100 - zerodha.on(d).total(*legs) / 100
            trades.append({"side": "buy" if side > 0 else "sell short", "net": round(net, 2), "entry": 500.0, "exit": last, "shares": 100,
                           "slippage": 15.0})  # fmt: skip
        days.open(d, accounts, ["S"], {}, {}, terms=terms)
        days.close(d, [{"id": e, "trades": trades, "refused": {}} for e in experiments])


def test_who_may_be_named(made: tuple[Path, str, str], now: Now, calendar: Calendar):
    _, good, bad = made
    c = forward.candidate(now, good)
    assert c.may and c.title == "Opening breakout"
    no = forward.candidate(now, bad)
    assert not no.may and no.why
    assert "no finished experiment" in forward.candidate(now, "Enothing").why
    late = replace(now, today=date(2027, 7, 15))
    assert "should have been checked again" in forward.candidate(late, good).why
    for names, when in (([], now), ([good, good], now), ([bad], now), ([good, bad], now), ([good], late)):
        with pytest.raises(NotNow):
            forward.begin(when, names, calendar, TERMS)
    assert forward.running(now.registry) is None and forward.accounts(now.registry) == []


def test_a_rejected_rule_stays_rejected_under_another_number(
    made: tuple[Path, str, str], now: Now, monkeypatch: pytest.MonkeyPatch
):
    """With another broker the same rule gets another number."""
    _, good, _ = made
    plan = now.registry.plan_of(good)
    assert plan is not None
    old = replace(plan, body={**plan.body, "experiment": "Eold"})
    real = Registry.plan_of
    monkeypatch.setattr(Registry, "plan_of", lambda self, e: old if e == "Eold" else real(self, e))
    assert forward.candidate(now, good).may
    now.registry.chain.append("forward result", {"plan": 1, "rules": {"Eold": {"judgement": {"verdict": REJECTED}}}})
    assert "rejected it already" in forward.candidate(now, good).why


def test_a_rule_that_was_never_seen_uses_the_locked_year_first(
    made: tuple[Path, str, str], now: Now, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(Registry, "seen", lambda self: set())
    assert "locked year first" in forward.candidate(now, made[1]).why


@pytest.mark.parametrize(
    "bps, without, verdict", [(12, 0, WORTH), (-12, 0, REJECTED), (2, 0, INCONCLUSIVE), (12, 25, WORTH), (12, 26, None)]
)
def test_from_plan_to_verdict(
    made: tuple[Path, str, str], now: Now, calendar: Calendar, tmp_path: Path, bps: float, without: int, verdict: str | None
):
    good, registry = made[1], now.registry
    row = forward.begin(now, [good], calendar, TERMS)
    [a] = forward.accounts(registry)
    assert (a.id, a.status) == (good, FORWARD) and a.rule.logic == shipped()["opening_breakout"].logic and a.status != OBSERVATION
    with pytest.raises(NotNow, match="running"):
        forward.begin(now, [good], calendar, TERMS)

    days = Days(tmp_path / "days.db", demo=True)
    whole = forward.sessions(row, calendar, days)
    assert whole[0] == date(2026, 12, 29) and len(whole) == 250 and row.body["days"] == [d.isoformat() for d in whole]
    follow(days, whole, [good], bps, seed=4, without=without, noise=200 if verdict == INCONCLUSIVE else 60)

    end = replace(now, today=date.fromordinal(whole[-1].toordinal() + 1), charges=fresh(now.charges))
    p = forward.progress(row, days, calendar, whole[60])
    assert (p["past"], p["followed"], p["ends"]) == (60, 60, whole[-1].isoformat()) and "luck" not in str(p)
    for early in (TODAY, whole[-1]):
        with pytest.raises(NotNow, match="ends after 250 sessions"):
            forward.finish(replace(end, today=early), days, calendar)
    with pytest.raises(NotNow, match=r"safe on record.*checked again"):  # the rates have not been looked at for a year
        forward.finish(replace(end, charges=now.charges), days, calendar)
    with pytest.raises(NotNow, match="planned with the charges of zerodha"):
        forward.finish(replace(end, charges=load_charges(Path("config"), "kotakneo")), days, calendar)
    out = forward.finish(end, days, calendar)
    rule = out["rules"][good]
    assert out["missed"] == without and len(rule["series"]) == 250 and rule["trades"] == 10 * (250 - without)
    if verdict is None:
        assert not out["valid"] and "judgement" not in rule
    else:
        assert out["valid"] and rule["judgement"]["verdict"] == verdict
    assert forward.running(registry) is None and forward.accounts(registry) == []
    with pytest.raises(NotNow, match="was used"):  # one plan in a calendar year
        forward.begin(replace(now, today=date(2026, 12, 31)), [good], calendar, TERMS)
    with pytest.raises(NotNow, match="no forward test"):
        forward.finish(end, days, calendar)
    assert forward.candidate(now, good).may == (verdict != REJECTED)


def test_the_end_is_open_while_the_next_calendar_is_not_known(
    made: tuple[Path, str, str], now: Now, calendar: Calendar, tmp_path: Path
):
    row = forward.begin(replace(now, today=date(2027, 3, 1)), [made[1]], calendar, TERMS)
    days = Days(tmp_path / "days.db", demo=True)
    assert forward.progress(row, days, calendar, date(2027, 3, 1))["ends"] is None
    with pytest.raises(NotNow, match="ends after 250 sessions"):
        forward.finish(replace(now, today=date(2027, 12, 31)), days, calendar)


def test_the_numbers_of_the_test_by_hand(made: tuple[Path, str, str], now: Now, calendar: Calendar, tmp_path: Path):
    good, days = made[1], Days(tmp_path / "days.db", demo=True)
    whole = forward.sessions(forward.begin(now, [good], calendar, TERMS), calendar, days)
    follow(days, whole, [good], 12, seed=3)
    end = replace(now, today=date(2028, 3, 1), charges=fresh(now.charges))
    r = forward.finish(end, days, calendar)["rules"][good]
    net = [sum(t["net"] for t in days.closed(d).body["accounts"][0]["trades"]) / 5e5 for d in whole]  # type: ignore[union-attr]
    np.testing.assert_allclose(np.array(r["series"]) * 1e-7, net, atol=1.01e-7)
    assert r["dear"] == pytest.approx(sum(net) - 250 * 10 * 15 / 5e5, abs=1e-6)  # the slippage once more
    assert r["needed"] == pytest.approx(5e-4 * 10 * 50_000 / 5e5)


def test_a_rate_that_changed_during_the_test_counts_from_its_first_day(
    made: tuple[Path, str, str], now: Now, calendar: Calendar, tmp_path: Path
):
    """The tax on sales doubles on 1 June 2027, and the program learns of it only at the end."""
    good, days = made[1], Days(tmp_path / "days.db", demo=True)
    whole = forward.sessions(forward.begin(now, [good], calendar, TERMS), calendar, days)
    follow(days, whole, [good], 12, seed=3)
    c = fresh(now.charges)
    old = c.rates["stt_sell"][-1]
    changed = (*c.rates["stt_sell"], replace(old, start=date(2027, 6, 1), value="0.0005"))
    new = Charges({**c.rates, "stt_sell": changed}, c.plans, c.broker, c.plan)
    r = forward.finish(replace(now, today=date(2028, 3, 1), charges=new), days, calendar)["rules"][good]
    x = np.array(r["series"]) * 1e-7
    net = np.array([sum(t["net"] for t in days.closed(d).body["accounts"][0]["trades"]) / 5e5 for d in whole])  # type: ignore[union-attr]
    later = np.array([d >= date(2027, 6, 1) for d in whole])
    np.testing.assert_allclose(x[~later], net[~later], atol=1.01e-7)
    np.testing.assert_allclose((net - x)[later], 10 * 12.5 / 5e5, rtol=0.02)  # 0.025% more of Rs 50,000 on every sale


def test_a_followed_day_cannot_be_called_a_holiday_afterwards(
    made: tuple[Path, str, str], now: Now, calendar: Calendar, config: Path, tmp_path: Path
):
    good, days = made[1], Days(tmp_path / "days.db", demo=True)
    plan = forward.begin(now, [good], calendar, TERMS)
    whole = forward.sessions(plan, calendar, days)
    missed = whole[200]
    follow(days, [d for d in whole if d != missed], [good], 12, seed=3)
    text = (config / "calendar.yaml").read_text(encoding="utf-8").replace("2027-12-31]", "2028-03-31]")
    text = text.replace("  2027: {", f"  2027: {{{whole[60]:%m-%d}: Extra, {missed:%m-%d}: Extra, ")
    (tmp_path / "calendar.yaml").write_text(text, encoding="utf-8")
    later = load_calendar(tmp_path / "calendar.yaml")
    assert whole[60] in forward.sessions(plan, later, days) and missed not in forward.sessions(plan, later, days)
    [extra] = set(forward.sessions(plan, later, days)) - set(whole)
    assert extra > whole[-1]  # a session that turned out to be a holiday is made up for at the end
    follow(days, [extra], [good], 12, seed=5)
    out = forward.finish(replace(now, today=date(2028, 3, 1), charges=fresh(now.charges)), days, later)
    assert out["missed"] == 0 and out["taken_out"] == [missed.isoformat()]


def test_days_followed_with_other_costs_do_not_count(made: tuple[Path, str, str], now: Now, calendar: Calendar, tmp_path: Path):
    good, days = made[1], Days(tmp_path / "days.db", demo=True)
    plan = forward.begin(now, [good], calendar, TERMS)
    whole = forward.sessions(plan, calendar, days)
    follow(days, whole[:3], [good], 12, terms={**TERMS, "fills": "none"})
    follow(days, whole[3:5], ["Eother"], 12)  # the program followed something else
    follow(days, whole[5:], [good], 12)
    assert forward.progress(plan, days, calendar, date(2028, 3, 1))["missed"] == 5
    out = forward.finish(replace(now, today=date(2028, 3, 1), charges=fresh(now.charges)), days, calendar)
    assert out["missed"] == 5 and not any(out["rules"][good]["series"][:5])


def test_rules_tested_together_share_the_five_percent(
    made: tuple[Path, str, str], now: Now, calendar: Calendar, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """A chance of 3% is enough for one rule, but not for one of two."""
    _, good, bad = made
    monkeypatch.setattr(forward, "candidate", lambda now, e: forward.Candidate(e, "", True, ""))
    monkeypatch.setattr(forward, "luck", lambda *a, **k: SimpleNamespace(alone=0.03))
    days = Days(tmp_path / "days.db", demo=True)
    whole = forward.sessions(forward.begin(now, [good, bad], calendar, TERMS), calendar, days)
    follow(days, whole, [good, bad], 12, seed=3)
    rules = forward.finish(replace(now, today=date(2028, 3, 1), charges=fresh(now.charges)), days, calendar)["rules"]
    assert not rules[good]["passes"] and not rules[bad]["passes"]
