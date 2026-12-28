"""A model that learns from the prices themselves, without any rule of thumb in front of it.

Twice a day every share may be bought or sold short and is held until the square-off. For each of these possible trades it is known what it
would have brought after costs. The model learns to expect that number from facts at the moment of the decision, again every quarter and on
the past only, and the most promising trades are made first. Holding for hours gives a move the time to become larger than its costs.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import replace
from functools import cached_property
from types import SimpleNamespace

import numpy as np

from truthchecker.core.hashing import digest
from truthchecker.data.raw import Bools
from truthchecker.research.predictor import Predicted, PredictorSettings
from truthchecker.rules.series import TableSeries
from truthchecker.rules.spec import Strategy
from truthchecker.trading.charges import Charges
from truthchecker.trading.engine import Signals
from truthchecker.trading.fills import FillSettings

TRAINED = "trained"
TITLE = "Model trained on prices alone"
VERSION = 1
TIMES = ("09:45", "11:30")
_EVERY = """schema: 1
id: every_{side}_{number}
version: 1
title: Every share, {side}, {time}
family: every_share
kind: other
about: Every share at one time of the day, held until the square-off. Only the raw material of the trained model.
entry:
  from: "{time}"
  until: "{time}"
  {side}: close > 0
exit:
  stop_distance: usual_range(20) / 100 * close
"""


def everything() -> dict[str, Strategy]:
    texts = [_EVERY.format(side=side, time=time, number=k + 1) for k, time in enumerate(TIMES) for side in ("long", "short")]
    return {s.doc.id: s for s in map(Strategy, texts)}


class Trained(Predicted):
    doc = SimpleNamespace(id=TRAINED, version=VERSION, title=TITLE, family=TRAINED, kind="other")

    def __init__(self, settings: PredictorSettings, charges: Charges, fills: FillSettings, value: float, flat_bar: int):
        super().__init__(everything(), settings, charges, fills, value, flat_bar)

    @property
    def text(self) -> str:
        return (
            f"Every share at {' and '.join(TIMES)}, long or short until the square-off, if a model expects a profit after costs. The model "
            f"is trained again each quarter on the past only; settings {digest(self.settings)[:16]}"
        )

    @cached_property
    def logic(self) -> str:
        return digest({"trained": VERSION, "model": super().logic})

    def signals(
        self, s: TableSeries, values: Mapping[str, float] | None = None, allowed: Bools | None = None
    ) -> tuple[Signals, dict[str, int]]:
        """The most promising trade is served first."""
        v = {**self.variants()[0], **(values or {})}
        whole, facts, brought = self._prepared(s, allowed)
        expected = self.expect(s.t, whole, facts, brought, self.settings.models[int(v["model"])])
        keep = np.flatnonzero(expected > v["margin_bps"])  # unknown is not enough
        return replace(whole.take(keep), rank=expected[keep]), {"not promising": len(whole) - len(keep)}


__all__ = ["TIMES", "TITLE", "TRAINED", "Trained", "everything"]
