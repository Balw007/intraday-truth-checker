"""How followed days differ from tested ones: missed bars, what the minute between signal and order really cost, and what the final
prices would have changed. This says nothing about whether a rule earns money."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np

from truthchecker.core.sessions import Calendar
from truthchecker.live.record import Days
from truthchecker.live.today import LATE, OFF

ENOUGH = 60  # days before the measured delay means much


def quality(days: Days, calendar: Calendar) -> dict[str, Any]:
    closed = days.closings()
    possible = sum(sum(role == "trade" for role in calendar.minutes(d).values()) for d in closed)
    moved: dict[str, dict[tuple[str, ...], tuple[float, float]]] = defaultdict(dict)
    missed = {LATE: 0, OFF: 0}
    for d, row in closed.items():
        for a in row.body["accounts"]:
            for why in missed:
                missed[why] += int(a["refused"].get(why, 0))
            for t in a["trades"]:
                if t.get("delay_assumed") is None or not t.get("bar_open"):
                    continue
                way = 1 if t["side"] == "buy" else -1  # one entry of several accounts counts once
                moved[d.isoformat()][t["stock"], t["side"], t["from"]] = (
                    (t["expected"] / t["bar_open"] - 1) * way * 1e4,
                    t["delay_assumed"] * 1e4,
                )
    per_day = [np.array(list(x.values())) for x in moved.values()]
    n = sum(len(x) for x in per_day)
    out: dict[str, Any] = {
        "days": len(closed),
        "enough": ENOUGH,
        "broke_off": sum(bool(r.body["note"]) for r in closed.values()),
        "bars_possible": possible,
        "bars_followed": sum(int(r.body["bars_worked_out"]) for r in closed.values()),
        "missed_signals": missed,
        "entries": n,
        "checked": [{"day": r.body["day"], "as_recorded": sum(r.body["as_recorded"].values()), "from_final_prices": sum(r.body["from_final_prices"].values())}
                    for r in days.chain.rows("checked")],
    }  # fmt: skip
    if n:
        mean = sum(float(x[:, 0].sum()) for x in per_day) / n
        parts = np.array([float((x[:, 0] - mean).sum()) for x in per_day])  # entries of one day are not independent
        out |= {
            "delay_bps": mean,
            "delay_error_bps": float(np.sqrt((parts**2).sum())) / n if len(per_day) > 1 else None,
            "delay_assumed_bps": sum(float(x[:, 1].sum()) for x in per_day) / n,
        }
    return out


__all__ = ["ENOUGH", "quality"]
