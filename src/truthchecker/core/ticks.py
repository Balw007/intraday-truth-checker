"""The smallest price step of the exchange, by date and price."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt

from truthchecker.core.errors import ConfigError
from truthchecker.core.settings import build, read_yaml


@dataclass(frozen=True)
class _Band:
    above: float  # price above which this step applies
    tick: float


@dataclass(frozen=True)
class _Table:
    start: date
    status: Literal["VERIFIED", "SECONDARY", "UNVERIFIED"]
    source: str
    bands: tuple[_Band, ...]
    note: str = ""


@dataclass(frozen=True)
class _File:
    schema: int
    checked_on: date
    tables: tuple[_Table, ...]


class Ticks:
    def __init__(self, tables: tuple[_Table, ...]):
        self._tables = sorted(tables, key=lambda t: t.start)
        for t in self._tables:
            if [b.above for b in t.bands] != sorted({b.above for b in t.bands}) or t.bands[0].above != 0:
                raise ConfigError(f"tick table of {t.start}: bands must start at 0 and rise")

    def of(self, day: date, price: npt.ArrayLike) -> npt.NDArray[np.float64]:
        """Step for prices on a day. The exchange fixes it once a month by the last closing price of the month before."""
        fits = [t for t in self._tables if t.start <= day]
        if not fits:
            raise ConfigError(f"no tick size is known for {day}")
        bands = fits[-1].bands
        p = np.asarray(price, dtype=float)
        at = np.searchsorted([b.above for b in bands], np.nan_to_num(p, nan=1e-9), side="left") - 1
        return np.where(np.isnan(p), np.nan, np.array([b.tick for b in bands])[np.maximum(at, 0)])


def load_ticks(path: Path) -> Ticks:
    raw = read_yaml(path)
    tables = [{("start" if k == "from" else k): v for k, v in dict(t).items()} for t in raw.get("tables", [])]
    f = build(_File, {**raw, "tables": tables}, path.name)
    if f.schema != 1:
        raise ConfigError(f"{path.name}: expected schema 1")
    return Ticks(f.tables)
