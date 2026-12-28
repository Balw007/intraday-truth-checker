"""The one opening of the locked year.

Up to three rules are named beforehand, each with the setting that won on the development days. The opening goes on record, then
all of them are run on the locked days once, and everything is shown. They share one 5% chance of a false alarm (Holm 1979). After
that these days are ordinary past days and can prove nothing more.

A rule cannot use the opening if results on these days are already known, for itself or for a rule that moves with it: the days
would not be unseen for it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from truthchecker.core.errors import HoldoutLocked
from truthchecker.data.dataset import Datasets
from truthchecker.data.raw import Floats
from truthchecker.evidence.blocks import blocks, holm, luck
from truthchecker.evidence.metrics import of_days, of_trades
from truthchecker.research.bench import DOUBLE, Bench
from truthchecker.research.experiment import STEP, Now, Rule, columns, judge_again
from truthchecker.research.judge import Evidence, Setting, Unseen, judge
from truthchecker.research.registry import Opening, Registry, stored
from truthchecker.trading.fills import FillSettings


@dataclass(frozen=True)
class Standing:
    """Whether a rule may be named for the opening, and why not."""

    experiment: str
    title: str
    may: bool
    why: str
    closest: str  # the already seen strategy it moves with most
    related: float


def standing(now: Now, experiment: str) -> Standing:
    registry, th = now.registry, now.th
    r = registry.result_of(experiment)
    if r is None:
        return Standing(experiment, "", False, "there is no finished experiment with this number", "", 0.0)
    body = r.body
    title = str(body["strategy"]["title"])
    seen = registry.seen()
    x = _series(body, body["final"]["id"])
    closest, related = "", 0.0
    missing = []
    for name in sorted(seen):
        rows = [q.body for q in registry.results_of_strategy(name) if q.body["calendar"] == body["calendar"]]
        if not rows:
            missing.append(name)
        for other in rows:
            for k in other["series"]:
                c = _correlation(x, _series(other, k))
                if abs(c) > abs(related):
                    closest, related = name, c

    def no(why: str) -> Standing:
        return Standing(experiment, title, False, why, closest, related)

    if registry.opening() is not None or registry.opened_elsewhere() is not None:
        return no("the holdout was opened before")
    if body["strategy"]["id"] in seen:
        return no("its results on these days were seen before the lock existed")
    if missing:
        return no(f"run these first, so that it can be compared with them: {', '.join(missing)}")
    if abs(related) > th.holdout.related_above:
        return no(f"its days move with those of {closest} (correlation {related:.2f}), whose results on these days are known")
    told, old = judge_again(body, now)
    if old:
        return no("program or rules have changed since; run the experiment again")
    if told.stage != "candidate" or told.open_points:
        return no(told.summary if told.stage != "candidate" else "still open: " + "; ".join(told.open_points))
    return Standing(experiment, title, True, "", closest, related)


def open_holdout(
    now: Now, experiments: Sequence[str], strategies: Mapping[str, Rule], datasets: Datasets, fills: FillSettings
) -> dict[str, Any]:
    """Open the locked days for these experiments, or finish an opening that broke off. Returns the body of the result row."""
    registry, th, names = now.registry, now.th, sorted(set(experiments))
    row = registry.opening()
    if row is None:
        if not 1 <= len(names) <= th.holdout.most_rules or len(names) != len(experiments):
            raise HoldoutLocked(f"name one to {th.holdout.most_rules} different experiments")
        bad = [s for s in (standing(now, e) for e in names) if not s.may]
        if bad:
            raise HoldoutLocked("; ".join(f"{s.title or s.experiment}: {s.why}" for s in bad))
        plans = [_plan(registry, e) for e in names]
        if len({p["bench"] for p in plans}) != 1 or len({p["strategy"]["logic"] for p in plans}) != len(names):
            raise HoldoutLocked("the experiments must be about the same prices and charges, and about different strategies")
        datasets.verify(plans[0]["dataset"], "holdout")  # an opening is not spent on prices that are missing or damaged
        registry.chain.verify()
        finals = {e: _result(registry, e)["final"] for e in names}
        row = registry.open_holdout(
            {
                "experiments": names,
                "finals": finals,
                "dataset": plans[0]["dataset"],
                "level": th.holdout.level,
                "opened_on": now.today.isoformat(),
            }
        )
    elif row.body["experiments"] != names:
        raise HoldoutLocked("the holdout was opened before. It is spent: new rules can only prove themselves on future sessions.")
    else:
        waits = [f"{e}: {why}" for e in names if (why := _changed(e, now))]
        if waits:
            raise HoldoutLocked("this opening broke off; it can be finished when this is settled: " + "; ".join(waits))
    data = datasets.load(row.body["dataset"], "holdout", Opening(registry, row))
    bench = Bench(data, now.charges, fills, "holdout")
    bench.stress = th.stress_slippage
    runs: dict[str, dict[str, Any]] = {}
    for e in names:
        s = strategies[e]
        if s.logic != _plan(registry, e)["strategy"]["logic"]:
            raise HoldoutLocked(f"{e}: this is not the strategy that was tested")
        signals, _ = s.signals(bench.series, row.body["finals"][e]["values"], bench.allowed)
        normal, dear = bench.trade(signals), bench.trade(signals, DOUBLE)
        x = np.asarray(stored(normal.net), float) * STEP
        t = th.test
        runs[e] = {
            "series": stored(normal.net), "luck": luck(x, None, 0, t.block_days, t.draws, t.seed).alone,
            "upper": float(blocks(x, t.block_days).bound(0.975)[0]), "needed": th.smallest_edge_bps / 1e4 * float(normal.value.mean()),
            "dear": float(dear.net.sum()), "days": of_days(x), "trades": of_trades(columns(normal.books[0]), len(x), bench.capital),
        }  # fmt: skip
    passes = holm([runs[e]["luck"] for e in names], th.holdout.level)
    out: dict[str, Any] = {
        "opening": row.n,
        "sessions": [bench.days[0].isoformat(), bench.days[-1].isoformat(), len(bench.days)],
        "rules": {},
    }
    for e, ok in zip(names, passes, strict=True):
        body, r = _result(registry, e), runs[e]
        raw, walk_days = body["evidence"], len(body["walk_series"])
        evidence = Evidence(**{**raw, "settings": tuple(Setting(**k) for k in raw["settings"])})
        both = (evidence.stress_mean * walk_days + r.pop("dear")) / (walk_days + len(r["series"]))
        verdict = judge(evidence, (), th, Unseen(r["luck"], ok, r["upper"], r["needed"], both), str(bench.days[0].year))
        out["rules"][e] = {**r, "passes": ok, "stress_mean": both, "judgement": verdict.plain()}
    return registry.chain.append("holdout result", out).body


def _changed(experiment: str, now: Now) -> str:
    """What is not as it was when the locked days were opened."""
    told, old = judge_again(_result(now.registry, experiment), now)
    return "the program has changed, run it again" if old else "; ".join(told.open_points)


def _plan(registry: Registry, experiment: str) -> dict[str, Any]:
    r = registry.plan_of(experiment)
    if r is None:
        raise HoldoutLocked(f"{experiment} is not on record")
    return r.body


def _result(registry: Registry, experiment: str) -> dict[str, Any]:
    r = registry.result_of(experiment)
    if r is None:
        raise HoldoutLocked(f"{experiment} has no result")
    return r.body


def _series(body: dict[str, Any], key: str) -> Floats:
    return np.asarray(body["series"][key], float) * STEP


def _correlation(a: Floats, b: Floats) -> float:
    return float(np.corrcoef(a, b)[0, 1]) if len(a) == len(b) and a.std() > 0 and b.std() > 0 else 0.0


__all__ = ["Standing", "open_holdout", "standing"]
