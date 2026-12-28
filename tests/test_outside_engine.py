"""The engine against backtesting.py, a library by other authors, on a rule written twice. Without costs both must make the same
trades at the same prices. The library is AGPL licensed: it is only used here and is not part of the program."""

from __future__ import annotations

import warnings
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from truthchecker.core.sessions import SLOTS, Calendar
from truthchecker.data.markets import invent
from truthchecker.rules.series import TableSeries
from truthchecker.rules.spec import Strategy
from truthchecker.trading.charges import load_charges
from truthchecker.trading.engine import Limits, run
from truthchecker.trading.fills import Costs

backtesting = pytest.importorskip("backtesting")

RULE = """
schema: 1
id: outside
version: 1
title: Opening breakout that leaves when the price comes back
family: outside
kind: opening-range breakout
about: Only for comparing engines.
let:
  top: opening_high(3)
  bottom: opening_low(3)
  usable: 0.1 <= (top - bottom) / bottom * 100 <= 2.5
entry:
  from: "09:35"
  until: "14:30"
  max_chase: 1
  long: usable and close > top
  short: usable and close < bottom
exit:
  long: {when: close < top}
  short: {when: close > bottom}
"""


def other() -> Any:
    class Breakout(backtesting.Strategy):  # type: ignore[misc, name-defined]
        def init(self) -> None:
            self.day, self.k, self.done, self.hi, self.lo = None, 0, False, 0.0, 0.0

        def next(self) -> None:
            now, close = self.data.index[-1], self.data.Close[-1]
            if now.date() != self.day:
                self.day, self.k, self.done = now.date(), 0, False
            self.k += 1
            minute = now.hour * 60 + now.minute
            if self.position and minute >= 895:  # the next first price is the one of 15:00
                self.position.close()
            elif self.k == 3:
                self.hi, self.lo = max(self.data.High[-3:]), min(self.data.Low[-3:])
                self.done = not 0.001 <= (self.hi - self.lo) / self.lo <= 0.025
            elif self.position:
                if (self.position.is_long and close < self.hi) or (self.position.is_short and close > self.lo):
                    self.position.close()
            elif self.k > 3 and not self.done and minute < 870 and not self.lo <= close <= self.hi:
                self.done = True
                (self.buy if close > self.hi else self.sell)(size=10)

    return Breakout


def test_same_trades_as_an_outside_library(calendar: Calendar, config: Path):
    days = tuple(calendar.full_days(date(2024, 1, 1), date(2024, 6, 28)))
    t = invent(days, stocks=3, seed=21, minute_history=False)
    signals, _ = Strategy(RULE).signals(TableSeries(t))
    none = np.zeros_like(t.open)
    free = Costs(
        none, none.copy(), none.copy(), none + np.inf, np.zeros(t.fault.shape), none.astype(np.int64), False, 0.0, 0.0, 1.0
    )
    mine = run(t, signals, free, load_charges(config), Limits.alone(1e6), 69).trades
    compared = 0
    for i, name in enumerate(t.symbols):
        at = [pd.Timestamp(d) + pd.Timedelta(minutes=555 + 5 * b) for d in days for b in range(SLOTS)]
        frame = pd.DataFrame({k.title(): getattr(t, k)[i].ravel() for k in ("open", "high", "low", "close", "volume")}, index=at)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            theirs = backtesting.Backtest(frame, other(), cash=1e7, commission=0, trade_on_close=False).run()["_trades"]
        a = [(x.day * SLOTS + x.entry_bar, x.day * SLOTS + x.exit_bar, x.side, round(x.entry_price, 2), round(x.exit_price, 2))
             for x in mine if x.stock == i]  # fmt: skip
        # the engine refuses the first day, because the price of the day before is not known
        rows = [r for r in theirs.itertuples() if r.EntryBar >= SLOTS]
        b = [(int(r.EntryBar), int(r.ExitBar), int(np.sign(r.Size)), round(r.EntryPrice, 2), round(r.ExitPrice, 2)) for r in rows]
        assert a == b, name
        compared += len(a)
    assert compared > 200
