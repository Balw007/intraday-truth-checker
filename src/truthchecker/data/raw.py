"""Bars of one stock exactly as the price service gave them, and the file they are kept in."""

from __future__ import annotations

import io
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pyarrow as pa
import pyarrow.parquet as pq

from truthchecker.core.errors import DataError
from truthchecker.core.hashing import digest_arrays
from truthchecker.core.sessions import IST
from truthchecker.records.files import read_bytes, write_whole

Floats = npt.NDArray[np.float64]
Ints = npt.NDArray[np.int64]
Bools = npt.NDArray[np.bool_]
PRICES = ("open", "high", "low", "close")
EPOCH = date(1970, 1, 1).toordinal()
_IST_MINUTES = 330


@dataclass(frozen=True)
class Raw:
    symbol: str
    minutes: int  # length of a bar
    start: Ints  # start of each bar in minutes since 1970, Indian time
    open: Floats
    high: Floats
    low: Floats
    close: Floats
    volume: Floats

    def __post_init__(self) -> None:
        if len({len(self.start), *(len(self.column(c)) for c in (*PRICES, "volume"))}) != 1:
            raise DataError(f"{self.symbol}: columns of different length")
        if np.any(np.diff(self.start) <= 0):
            raise DataError(f"{self.symbol}: bars are doubled or not in the order of time")

    def __len__(self) -> int:
        return len(self.start)

    def column(self, name: str) -> Floats:
        values: Floats = getattr(self, name)
        return values

    @property
    def day(self) -> Ints:
        """Date ordinal of each bar."""
        return self.start // 1440 + EPOCH

    @property
    def minute(self) -> Ints:
        return self.start % 1440

    def take(self, keep: Bools) -> Raw:
        return Raw(self.symbol, self.minutes, self.start[keep], *(self.column(c)[keep] for c in (*PRICES, "volume")))

    def between(self, first: date, last: date) -> Raw:
        return self.take((self.day >= first.toordinal()) & (self.day <= last.toordinal()))

    def fingerprint(self) -> str:
        return digest_arrays({"start": self.start, **{c: self.column(c) for c in (*PRICES, "volume")}})


def empty(symbol: str, minutes: int) -> Raw:
    none = np.zeros(0)
    return Raw(symbol, minutes, np.zeros(0, np.int64), none, none, none, none, none)


def joined(a: Raw, b: Raw) -> Raw:
    """`b` follows `a`."""
    if (a.symbol, a.minutes) != (b.symbol, b.minutes):
        raise DataError("bars of different stocks or lengths cannot be joined")
    return Raw(a.symbol, a.minutes, np.concatenate([a.start, b.start]),
               *(np.concatenate([a.column(c), b.column(c)]) for c in (*PRICES, "volume")))  # fmt: skip


def write_raw(path: Path, raw: Raw) -> None:
    utc = pa.array((raw.start - _IST_MINUTES) * 60_000_000, pa.timestamp("us", tz="UTC")).cast(pa.timestamp("us", tz=IST))
    table = pa.table({**{c: raw.column(c) for c in (*PRICES, "volume")}, "time": utc})
    out = io.BytesIO()
    pq.write_table(table, out)
    write_whole(path, out.getvalue())


def read_raw(path: Path, symbol: str, minutes: int) -> Raw:
    """Raises DataError if the contents are wrong, and waits if another program has the file open."""
    data = read_bytes(path)
    try:
        table = pq.read_table(io.BytesIO(data))
        cols = {c: np.asarray(table.column(c).to_numpy(), dtype=np.float64) for c in (*PRICES, "volume")}
        t = table.column("time")
        if not pa.types.is_timestamp(t.type) or t.type.tz is None:
            raise DataError(f"{path.name}: times without a time zone")
        us = t.cast(pa.timestamp("us", tz="UTC")).to_numpy().astype("datetime64[us]").astype(np.int64)
    except DataError:
        raise
    except (pa.ArrowException, KeyError, ValueError, TypeError, OSError) as exc:
        raise DataError(f"{path.name} is damaged or not a price file ({type(exc).__name__})") from None
    if np.any(us % 60_000_000):
        raise DataError(f"{path.name}: bars that do not start on a full minute")
    return Raw(symbol, minutes, us // 60_000_000 + _IST_MINUTES, *(cols[c] for c in (*PRICES, "volume")))
