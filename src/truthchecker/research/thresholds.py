"""config/verdict.yaml, read strictly."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

from truthchecker.core.errors import ConfigError
from truthchecker.core.settings import build, read_yaml


@dataclass(frozen=True)
class Test:
    block_days: int
    draws: int
    seed: int
    level: float
    leave_out_below: float


@dataclass(frozen=True)
class Sample:
    active_days: int
    active_blocks_share: float


@dataclass(frozen=True)
class WalkForward:
    first_test: date
    skip_days: int


@dataclass(frozen=True)
class Gap:
    once_in_days: int
    loss_pct: float


@dataclass(frozen=True)
class Drawdown:
    most_pct: float
    quantile: float
    paths: int
    year_blocks: int


@dataclass(frozen=True)
class Holdout:
    most_rules: int
    level: float
    related_above: float


@dataclass(frozen=True)
class Forward:
    sessions: int
    level: float


@dataclass(frozen=True)
class Thresholds:
    version: int
    fixed_on: date
    test: Test
    smallest_edge_bps: float
    sample: Sample
    walk_forward: WalkForward
    stress_slippage: float
    without_best_days_pct: float
    without_best_stock_left: float
    gap: Gap
    drawdown: Drawdown
    months_positive: float
    coverage: float
    holdout: Holdout
    forward: Forward

    def __post_init__(self) -> None:
        shares = (
            self.test.level, self.sample.active_blocks_share, self.without_best_stock_left, self.drawdown.quantile,
            self.months_positive, self.coverage, self.holdout.level, self.holdout.related_above, self.forward.level,
        )  # fmt: skip
        if self.version != 2 or not all(0 < s <= 1 for s in shares):
            raise ConfigError("verdict.yaml: expected version 2, and shares and levels between 0 and 1")
        if self.test.level > 0.05 or self.holdout.level > 0.05 or self.forward.level > 0.05 or self.test.draws < 999:
            raise ConfigError("verdict.yaml: levels above 5% or fewer than 999 draws are not accepted")
        if self.stress_slippage < 1 or self.smallest_edge_bps <= 0 or self.test.leave_out_below > -1:
            raise ConfigError(
                "verdict.yaml: a stress below 1, no smallest edge, or leaving out more than clear losers is not accepted"
            )


def load_thresholds(path: Path) -> Thresholds:
    return build(Thresholds, read_yaml(path), path.name)
