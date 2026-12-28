"""How long does each part take? Run with the folder of the program: python tools/performance.py FOLDER"""

import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

from truthchecker.app.place import Place
from truthchecker.app.report import report
from truthchecker.app.views import Views
from truthchecker.app.workspace import Workspace
from truthchecker.evidence.blocks import luck
from truthchecker.evidence.walk import walk_forward
from truthchecker.research.bench import Bench
from truthchecker.rules.series import TableSeries
from truthchecker.rules.spec import shipped
from truthchecker.trading.fills import measure

ws, out = Workspace(Place(Path(sys.argv[1]))), {}


def timed(name, work, times=3):
    took = []
    for _ in range(times):
        t = time.perf_counter()
        result = work()
        took.append(time.perf_counter() - t)
    out[name] = round(min(took), 3)
    return result


data = timed("load and check a dataset", lambda: ws.datasets.load(ws.newest_dataset()))
bench = Bench(data, ws.charges(), ws.fills)
timed("costs of every bar", lambda: measure(data.tables, ws.fills, 50_000))
signals = timed(
    "signals of all nine strategies",
    lambda: {k: r.signals(TableSeries(data.tables), None, bench.allowed)[0] for k, r in shipped().items()},
)
r = timed("trade one strategy, five orders of service", lambda: bench.trade(signals["opening_breakout"]))
x = r.net[:, None] + 1e-5 * np.random.default_rng(1).normal(size=(len(r.net), 50))
timed("luck among 50 tries, 9,999 draws", lambda: luck(x[:, 0], x[:, 1:], 0, 10, 9999, 1))
timed("walk-forward of 50 settings", lambda: walk_forward(x, bench.days, date(2023, 1, 1), 5))
v = Views(ws)
first = next(e["id"] for e in v.experiments() if e["state"] == "done")
timed("page of one test", lambda: v.experiment(first))
timed("saved report", lambda: report(v, first))
out["shares"], out["sessions"], out["signals of all strategies"] = (
    len(data.tables.symbols),
    len(data.tables.days),
    sum(len(s) for s in signals.values()),
)
print(json.dumps(out, indent=1))
