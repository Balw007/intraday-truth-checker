"""The verdict: every piece of evidence must be able to change it, and none can be missing."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from truthchecker.core.errors import ConfigError, InvalidRun
from truthchecker.research.judge import INCONCLUSIVE, REJECTED, WORTH, Evidence, Setting, Unseen, checks, hopeless, judge
from truthchecker.research.thresholds import Thresholds, load_thresholds


@pytest.fixture(scope="module")
def th(config: Path) -> Thresholds:
    return load_thresholds(config / "verdict.yaml")


GOOD = Evidence(
    settings=(Setting("a", 0.0012, 0.0005, True), Setting("b", 0.0002, 0.0005, True, 0.0003, 0.0005)),
    chosen=True, active_days=100, enough=True, luck=0.05, tried=40, walk_luck=0.05, walk_mean=0.0006, walk_active_days=100, walk_enough=True,
    stress_mean=1e-6, without_best_days=0.01, left_without_best_stock=0.5, without_best_year=0.01, after_gap=1e-6, fall=0.2, months=0.5,
    control_luck=0.05, worst_order_mean=1e-6,
)  # fmt: skip
SURE = Unseen(luck=0.01, passes=True, upper=0.002, needed=0.0005, stress_mean=0.0001)


def test_everything_just_good_enough(th: Thresholds):
    assert all(c.passed for c in checks(GOOD, th)) and len(checks(GOOD, th)) == 13
    j = judge(GOOD, (), th)
    assert (j.verdict, j.stage) == (INCONCLUSIVE, "candidate") and not j.reasons
    j = judge(GOOD, (), th, SURE)
    assert (j.verdict, j.stage) == (WORTH, "confirmed") and "no promise" in j.summary


@pytest.mark.parametrize("change, check", [
    ({"enough": False}, "sample"), ({"chosen": False}, "chosen"), ({"luck": 0.0501}, "luck"),
    ({"walk_luck": 0.0501}, "walk"), ({"walk_mean": -1e-9}, "walk"), ({"walk_enough": False}, "walk"),
    ({"stress_mean": 0.0}, "stress"), ({"without_best_days": 0.0}, "best days"), ({"left_without_best_stock": 0.49}, "best stock"),
    ({"without_best_year": 0.0}, "best year"), ({"after_gap": 0.0}, "gap"), ({"fall": 0.2001}, "fall"), ({"months": 0.49}, "months"),
    ({"control_luck": 0.0501}, "control"), ({"worst_order_mean": 0.0}, "order"),
])  # fmt: skip
def test_each_check_can_stop_a_verdict_alone(th: Thresholds, change: dict[str, float], check: str):
    e = replace(GOOD, **change)  # type: ignore[arg-type]
    assert [c.id for c in checks(e, th) if not c.passed] == [check]
    j = judge(e, (), th, SURE)
    assert j.verdict == INCONCLUSIVE and j.stage == "development" and len(j.reasons) == 1
    assert judge(GOOD, (), th, SURE).verdict == WORTH


def test_what_is_not_confirmed_stops_a_good_verdict_only(th: Thresholds):
    j = judge(GOOD, ["the broker is not known"], th, SURE)
    assert (j.verdict, j.stage, j.open_points) == (INCONCLUSIVE, "candidate", ("the broker is not known",))
    assert "Settle this: the broker is not known." in j.next
    assert judge(LOSER, ["the broker is not known"], th).verdict == REJECTED


LOSER = replace(
    GOOD, settings=(Setting("a", 0.0004, 0.0005, True, 0.0004, 0.0005), Setting("b", -0.001, 0.0005, True, -0.001, 0.0005)),
    luck=1.0, walk_luck=1.0, walk_mean=-0.001,
)  # fmt: skip


def test_rejected_needs_proof_too(th: Thresholds):
    """Every setting must be measured, below the smallest useful edge, and stay there when orders are cheaper."""
    assert hopeless(LOSER) and judge(LOSER, (), th).verdict == REJECTED
    first, second = LOSER.settings
    for k in (
        replace(first, upper=0.0005), replace(first, usable=False), replace(first, cheap_upper=0.0005), replace(first, cheap_upper=None),
        replace(first, cheap_needed=None),
    ):  # fmt: skip
        e = replace(LOSER, settings=(k, second))
        assert not hopeless(e) and judge(e, (), th).verdict == INCONCLUSIVE


def test_a_real_but_useless_edge_is_rejected(th: Thresholds):
    e = replace(GOOD, settings=(Setting("a", 0.0003, 0.0005, True, 0.0004, 0.0005),), luck=0.001, walk_luck=0.001)
    assert judge(e, (), th).verdict == REJECTED


@pytest.mark.parametrize("unseen, verdict, stage", [
    (SURE, WORTH, "confirmed"),
    (replace(SURE, passes=False, luck=0.2), INCONCLUSIVE, "closed"),
    (replace(SURE, stress_mean=0.0), INCONCLUSIVE, "closed"),
    (replace(SURE, passes=False, luck=0.7, upper=0.0004), REJECTED, "closed"),
])  # fmt: skip
def test_unseen_days(th: Thresholds, unseen: Unseen, verdict: str, stage: str):
    j = judge(GOOD, (), th, unseen)
    assert (j.verdict, j.stage) == (verdict, stage)


@pytest.mark.parametrize("name", [k for k, v in vars(GOOD).items() if isinstance(v, float)])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_a_missing_number_is_never_a_verdict(th: Thresholds, name: str, bad: float):
    with pytest.raises(InvalidRun, match=name):
        judge(replace(GOOD, **{name: bad}), (), th, SURE)


def test_other_missing_parts(th: Thresholds):
    nan = float("nan")
    for e in (
        replace(GOOD, settings=(Setting("a", nan, 0.1, True),)), replace(GOOD, settings=(Setting("a", 0.1, nan, True),)),
        replace(GOOD, settings=()), replace(GOOD, luck=0.0), replace(GOOD, luck=1.5), replace(GOOD, control_luck=-0.1),
    ):  # fmt: skip
        with pytest.raises(InvalidRun):
            judge(e, (), th)
    for k in ("luck", "upper", "needed", "stress_mean"):
        with pytest.raises(InvalidRun):
            judge(GOOD, (), th, replace(SURE, **{k: nan}))


@pytest.mark.parametrize("old, new", [
    ("level: 0.05                 #", "level: 0.10                 #"), ("draws: 9999", "draws: 99"), ("version: 2", "version: 3"),
    ("stress_slippage: 2.0", "stress_slippage: 0.5"), ("leave_out_below: -2.0", "leave_out_below: 0.5"), ("coverage: 0.95", "coverage: 95"),
    ("smallest_edge_bps: 5", "smallest_edge_bps: 0"), ("months_positive: 0.5", "months_positive: 0.5\nextra: 1"),
])  # fmt: skip
def test_loosened_or_odd_rules_are_refused(config: Path, tmp_path: Path, old: str, new: str):
    text = (config / "verdict.yaml").read_text(encoding="utf-8")
    assert old in text
    (tmp_path / "verdict.yaml").write_text(text.replace(old, new), encoding="utf-8")
    with pytest.raises(ConfigError):
        load_thresholds(tmp_path / "verdict.yaml")


def test_the_judge_knows_nothing_but_numbers():
    """It imports neither prices nor strategies nor their settings, so it cannot make exceptions for a rule."""
    import truthchecker.research.judge as j

    text = Path(j.__file__).read_text(encoding="utf-8")
    assert not any(f"truthchecker.{k}" in text for k in ("data", "rules", "trading", "records"))
