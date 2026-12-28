"""The seven rules of the first bot as they were written then, kept only to compare the new rule files with them."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from truthchecker.data.raw import Floats, Ints

OPEN, LAST_ENTRY = 555, 870


@dataclass(frozen=True)
class Enter:
    side: str
    stop: float
    distance: float  # of the target from the price


Hit = tuple[int, Enter]  # bar whose close gives the signal, and the order
Scan = Callable[[Ints, Floats, Floats, Floats, Floats], Hit | None]


def breakout(target_r: float) -> Scan:
    def scan(minutes: Ints, o: Floats, h: Floats, low: Floats, c: Floats) -> Hit | None:
        k = 3
        hi, lo = float(h[:k].max()), float(low[:k].min())
        if not 0.10 <= (hi - lo) / lo * 100 <= 2.50:
            return None
        out = (c[k:] > hi) | (c[k:] < lo) | (minutes[k:] >= LAST_ENTRY)
        i = k + int(np.argmax(out))
        if not out[i - k] or minutes[i] >= LAST_ENTRY:
            return None
        distance = target_r * (hi - lo)
        return (i, Enter("long", lo, distance)) if c[i] > hi else (i, Enter("short", hi, distance))

    return scan


def failed_breakout(target_r: float) -> Scan:
    def scan(minutes: Ints, o: Floats, h: Floats, low: Floats, c: Floats) -> Hit | None:
        k, wait = 3, 6
        hi, lo = float(h[:k].max()), float(low[:k].min())
        n = int(np.searchsorted(minutes, LAST_ENTRY))
        broke = np.flatnonzero((c[k:n] > hi) | (c[k:n] < lo))
        if not len(broke):
            return None
        a = k + int(broke[0])
        back = c[a + 1 : min(n, a + 1 + wait)]
        inside = np.flatnonzero((back > lo) & (back < hi))
        if not len(inside):
            return None
        i = a + 1 + int(inside[0])
        distance = target_r * (hi - lo)
        if c[a] > hi:
            return i, Enter("short", float(h[a : i + 1].max()), distance)
        return i, Enter("long", float(low[a : i + 1].min()), distance)

    return scan


def day_move(target_r: float, at_bar: int = 11, least: float = 0.4, most: float = 3.0, fade: bool = False) -> Scan:
    def scan(minutes: Ints, o: Floats, h: Floats, low: Floats, c: Floats) -> Hit | None:
        opened, price = float(o[0]), float(c[at_bar])
        move = price - opened
        if not least <= abs(move) / opened * 100 <= most:
            return None
        risk = abs(move) / 2
        side = "long" if (move > 0) != fade else "short"
        return at_bar, Enter(side, price - risk if side == "long" else price + risk, target_r * risk)

    return scan


RULES: dict[str, Scan] = {
    "breakout_1r": breakout(1.0),
    "breakout_2r": breakout(2.0),
    "reversal_1r": failed_breakout(1.0),
    "momentum_1r": day_move(1.0),
    "momentum_2r": day_move(2.0),
    "afternoon_1r": day_move(1.0, at_bar=50),
    "stretch_1r": day_move(1.0, at_bar=23, least=1.5, most=6.0, fade=True),
}
