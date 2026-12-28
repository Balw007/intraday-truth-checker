"""How often does this program err? Rules whose truth is known are run on the real development prices.

A rule enters at random moments, long or short at random, and leaves an hour later. It knows nothing, so before costs it must come
out at zero, and it must not pass the checks. In a second round the same rules are given a known edge by letting them see the future
part of the time. Then the checks should let them through, the more often the larger the edge. Each rule is judged as if it were the
only one ever tried. Nothing here says anything about a real strategy.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np

from truthchecker.core.hashing import digest
from truthchecker.data.raw import Bools, Floats
from truthchecker.research.bench import Bench
from truthchecker.research.experiment import Experiment
from truthchecker.research.registry import Tried
from truthchecker.research.thresholds import Thresholds
from truthchecker.rules.series import TableSeries
from truthchecker.trading.engine import NEVER, Signals

HOLD = 12  # bars


@dataclass(frozen=True)
class RandomRule:
    """Enters each stock on a quarter of the days. `sees`: part of the entries whose side is chosen by the price an hour later."""

    seed: int
    sees: float = 0.0
    share: float = 0.25
    doc: Any = field(
        default_factory=lambda: SimpleNamespace(
            id="random_entries", version=1, title="Random entries", family="control", kind="other"
        )
    )
    text: str = "random entries"

    @property
    def logic(self) -> str:
        return digest({"random": self.seed, "sees": self.sees, "share": self.share})

    def variants(self) -> list[dict[str, float]]:
        return [{}]

    def signals(
        self, s: TableSeries, values: Mapping[str, float] | None, allowed: Bools | None
    ) -> tuple[Signals, dict[str, int]]:
        t, rng = s.t, np.random.default_rng(self.seed)
        shape = t.fault.shape
        on = rng.random(shape) < self.share
        bar = rng.integers(6, 54, shape)
        side = rng.choice([-1, 1], shape)
        looks = rng.random(shape) < self.sees
        stock, day = np.nonzero(on & t.member & (np.ones(shape, bool) if allowed is None else allowed))
        b = bar[stock, day]
        good = s.good[stock, day, b]
        stock, day, b = stock[good], day[good], b[good]
        first, last = t.open[stock, day, b + 1], t.open[stock, day, b + 1 + HOLD]
        move = np.nan_to_num(last / first - 1)
        way = np.where(looks[stock, day] & (move != 0), np.sign(move), side[stock, day]).astype(np.int64)
        order = np.lexsort((stock, b, day))
        stock, day, b, way = stock[order], day[order], b[order], way[order]
        n, none = len(stock), np.full(len(stock), np.nan)
        return Signals(
            stock, day, b, way, t.close[stock, day, b], none, none, np.full(n, NEVER), np.full(n, HOLD), np.zeros(n)
        ), {}


class _Alone(Experiment):
    """An experiment that leaves no trace and does not mind being shown the future."""

    def _more(self, best: int, x: Floats) -> dict[str, Any]:
        return {}

    def _files(self, walk: Any, best: int) -> dict[str, str]:
        return {}


NOBODY = SimpleNamespace(tried=lambda *a, **k: Tried(np.zeros((0, 0)), (), 0))


def usual_move(bench: Bench) -> float:
    """Average size of the move within an hour, in bps, over the bars at which random rules enter."""
    t = bench.t
    with np.errstate(invalid="ignore"):
        move = np.abs(t.open[:, bench.start :, 7 + HOLD : 55 + HOLD] / t.open[:, bench.start :, 7:55] - 1)
    return float(np.nanmean(np.where(t.fault[:, bench.start :, None] >= 75, move, np.nan)) * 1e4)


def round_of(
    bench: Bench, th: Thresholds, rules: int, edge_bps: float, first_seed: int = 1, progress: Callable[[int], None] | None = None
) -> dict[str, Any]:
    """`edge_bps`: average result before costs that is planted into every trade."""
    th = replace(th, test=replace(th.test, draws=1999), drawdown=replace(th.drawdown, paths=1000))
    sees = edge_bps / usual_move(bench)
    rows: list[dict[str, Any]] = []
    for k in range(rules):
        x = _Alone(RandomRule(first_seed + k, sees), bench, NOBODY, th, Path())  # type: ignore[arg-type]
        body = x._work(date(2026, 12, 27))
        t = body["in_hindsight"]["trades"]
        checks = {c["id"]: c["passed"] for c in body["judgement"]["checks"]}
        rows.append({"before": t["before_costs_bps"], "after": t["expectancy_bps"], "trades": t["trades"], "passes": all(checks.values()),
                     "rejected": body["judgement"]["verdict"] == "REJECTED", "checks": checks})  # fmt: skip
        if progress:
            progress(k + 1)
    before, after = (np.array([r[k] for r in rows]) for k in ("before", "after"))
    n = len(rows)
    return {
        "rules": n, "planted_bps": edge_bps, "part_of_entries_that_see": sees, "trades_per_rule": float(np.mean([r["trades"] for r in rows])),
        "before_costs_bps": float(before.mean()), "before_costs_error": float(before.std(ddof=1) / np.sqrt(n)) if n > 1 else None,
        "after_costs_bps": float(after.mean()), "pass_every_check": sum(r["passes"] for r in rows) / n,
        "rejected": sum(r["rejected"] for r in rows) / n,
        "by_check": {k: sum(r["checks"][k] for r in rows) / n for k in rows[0]["checks"]},
    }  # fmt: skip


def save(rounds: list[dict[str, Any]], bench: Bench, path: Path) -> None:
    about = {
        "dataset": bench.data.id,
        "sessions": len(bench.days),
        "stocks": len(bench.t.symbols),
        "broker": bench.charges.broker,
        "rounds": rounds,
    }
    path.write_text(json.dumps(about, indent=1), encoding="utf-8")


__all__ = ["RandomRule", "round_of", "save", "usual_move"]
