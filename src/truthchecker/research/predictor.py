"""A model that chooses among the signals of several rules, retrained every quarter on the past only.

For each signal it is known what a trade of its own would have brought after costs. The model learns to expect that number from a
handful of facts at the moment of the signal. In the next quarter only signals with a high enough expectation are traded. The
result is a rule like any other: it goes through the same experiment, with the same checks and the same count of tries.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from functools import cached_property
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from truthchecker.core.errors import ConfigError
from truthchecker.core.hashing import digest
from truthchecker.core.settings import build, read_yaml
from truthchecker.data.raw import Bools, Floats, Ints
from truthchecker.data.tables import Tables
from truthchecker.research.together import merge
from truthchecker.rules.language import NUMBER, Names, check, parse, work_out
from truthchecker.rules.series import FIELDS, FUNCTIONS, PRICE_FIELDS, TableSeries
from truthchecker.rules.spec import Strategy
from truthchecker.trading.charges import Charges
from truthchecker.trading.engine import Limits, Signals, run
from truthchecker.trading.fills import FillSettings, measure

VERSION = 1


@dataclass(frozen=True)
class Line:
    strength: float


@dataclass(frozen=True)
class Trees:
    rounds: int
    leaves: int
    learning_rate: float
    least_in_leaf: int


@dataclass(frozen=True)
class PredictorSettings:
    version: int
    fixed_on: date
    first_test: date
    skip_days: int
    least_signals: int
    models: tuple[str, ...]
    margins_bps: tuple[float, ...]
    line: Line
    trees: Trees
    facts: dict[str, str]
    with_side: dict[str, str]

    def __post_init__(self) -> None:
        if self.version != 1 or not set(self.models) <= {"line", "trees"} or not self.models or not self.margins_bps:
            raise ConfigError("predictor.yaml: expected version 1 and the models line or trees")


def load_predictor(path: Path) -> PredictorSettings:
    return build(PredictorSettings, read_yaml(path), path.name)


Model = Callable[[Floats], Floats]


class Predicted:
    """The rules of `bases` with a model in front. Satisfies what an experiment needs of a strategy."""

    def __init__(
        self,
        bases: Mapping[str, Strategy],
        settings: PredictorSettings,
        charges: Charges,
        fills: FillSettings,
        value: float,
        flat_bar: int,
    ):
        self.bases, self.settings, self.charges, self.fills, self.value, self.flat_bar = (
            dict(bases),
            settings,
            charges,
            fills,
            value,
            flat_bar,
        )
        names = Names(FIELDS, PRICE_FIELDS, FUNCTIONS, {}, {})
        self._facts = []
        for sided, group in ((False, settings.facts), (True, settings.with_side)):
            for name, text in group.items():
                tree = parse(text, f"fact {name}")
                if check(tree, names, f"fact {name}") != NUMBER:
                    raise ConfigError(f"predictor.yaml: {name} must be a number")
                self._facts.append((name, tree, sided))
        self._names = names
        self._kept: tuple[TableSeries, tuple[Signals, Floats, Floats]] | None = None  # for the tables they were worked out from

    doc = SimpleNamespace(
        id="predictor", version=VERSION, title="Predictor in front of the shipped rules", family="predictor", kind="other"
    )

    @property
    def text(self) -> str:
        return f"Predictor over {', '.join(self.bases)}; settings {digest(self.settings)[:16]}"

    @cached_property
    def logic(self) -> str:
        import sklearn

        return digest(
            {
                "predictor": VERSION,
                "settings": self.settings,
                "learn": sklearn.__version__,
                "bases": {k: r.logic for k, r in self.bases.items()},
            }
        )

    def variants(self) -> list[dict[str, float]]:
        return [{"model": float(m), "margin_bps": g} for m in range(len(self.settings.models)) for g in self.settings.margins_bps]

    # --- one table -------------------------------------------------------------------------------

    def _prepared(self, s: TableSeries, allowed: Bools | None) -> tuple[Signals, Floats, Floats]:
        """All signals of the rules, the facts of each, and what each would have brought alone after costs, in bps."""
        if self._kept is not None and self._kept[0] is s:
            return self._kept[1]
        whole, owner = merge({k: r.signals(s, None, allowed)[0] for k, r in self.bases.items()})
        costs = measure(s.t, self.fills, self.value)
        brought = np.full(len(whole), np.nan)
        for x in run(s.t, whole, costs, self.charges, Limits.alone(self.value), self.flat_bar).trades:
            brought[x.signal] = x.net / x.value * 1e4
        self._kept = s, (whole, self.facts(s, whole, owner), brought)
        return self._kept[1]

    def facts(self, s: TableSeries, whole: Signals, owner: Ints) -> Floats:
        at = whole.stock, whole.day, whole.bar
        cols = []
        for _, tree, sided in self._facts:
            x = np.broadcast_to(work_out(tree, s, self._names, {}), s.good.shape)[at]
            cols.append(x * whole.side if sided else x)
        with np.errstate(invalid="ignore"):
            room = np.abs(whole.price - whole.stop) / whole.price * 1e4
        cols += [whole.side.astype(float), room, *((owner == k).astype(float) for k in range(len(self.bases)))]
        return np.column_stack(cols)

    def signals(
        self, s: TableSeries, values: Mapping[str, float] | None = None, allowed: Bools | None = None
    ) -> tuple[Signals, dict[str, int]]:
        v = {**self.variants()[0], **(values or {})}
        whole, facts, brought = self._prepared(s, allowed)
        expected = self.expect(s.t, whole, facts, brought, self.settings.models[int(v["model"])])
        keep = expected > v["margin_bps"]  # unknown is not enough
        return whole.take(np.flatnonzero(keep)), {"not promising": int((~keep).sum())}

    def expect(self, t: Tables, whole: Signals, facts: Floats, brought: Floats, model: str) -> Floats:
        """What the model of each quarter expects of the signals in that quarter, in bps after costs."""
        out = np.full(len(whole), np.nan)
        quarters: dict[tuple[int, int], list[int]] = {}
        for j, d in enumerate(t.days):
            if d >= self.settings.first_test:
                quarters.setdefault((d.year, (d.month - 1) // 3), []).append(j)
        for at in quarters.values():
            now = (whole.day >= at[0]) & (whole.day <= at[-1])
            past = (whole.day < at[0] - self.settings.skip_days) & np.isfinite(brought)
            if now.any() and int(past.sum()) >= self.settings.least_signals:
                out[now] = self.learn(model, facts[past], brought[past])(facts[now])
        return out

    def learn(self, model: str, x: Floats, y: Floats) -> Model:
        """Wild results are cut at the 1st and 99th percentile, so that a few days do not decide what is learned."""
        y = np.clip(y, *np.quantile(y, (0.01, 0.99)))
        if model == "line":
            return _line(x, y, self.settings.line.strength)
        from sklearn.ensemble import HistGradientBoostingRegressor
        from threadpoolctl import threadpool_limits

        k = self.settings.trees
        m = HistGradientBoostingRegressor(
            max_iter=k.rounds,
            max_leaf_nodes=k.leaves,
            learning_rate=k.learning_rate,
            min_samples_leaf=k.least_in_leaf,
            early_stopping=False,
            random_state=0,
        )
        with threadpool_limits(1):
            m.fit(x, y)

        def guess(z: Floats) -> Floats:
            with threadpool_limits(1):
                return np.asarray(m.predict(z))

        return guess


def _line(x: Floats, y: Floats, strength: float) -> Model:
    """Ridge regression on standardised facts. Unknown facts count as usual ones, and far-out ones are cut."""
    middle = np.nanmedian(x, axis=0)
    low, high = np.nanquantile(x, 0.01, axis=0), np.nanquantile(x, 0.99, axis=0)

    def clean(z: Floats) -> Floats:
        return np.clip(np.where(np.isfinite(z), z, middle), low, high)

    a = clean(x)
    mean, sd = a.mean(axis=0), a.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    a = (a - mean) / sd
    w = np.linalg.solve(a.T @ a + strength * np.eye(a.shape[1]), a.T @ (y - y.mean()))
    base = float(y.mean())
    return lambda z: np.asarray(base + (clean(z) - mean) / sd @ w)


__all__ = ["Predicted", "PredictorSettings", "load_predictor"]
