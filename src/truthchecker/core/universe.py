"""Which stocks may be traded on which day."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Literal

from truthchecker.core.errors import ConfigError
from truthchecker.core.settings import build, read_yaml

SYMBOL = re.compile(r"[A-Z0-9][A-Z0-9&-]{0,19}")


def check_symbol(symbol: str) -> str:
    """Stock names become file names, so only what the exchange uses is allowed."""
    if not SYMBOL.fullmatch(symbol):
        raise ConfigError(f"{symbol!r} is not a stock symbol")
    return symbol


@dataclass(frozen=True)
class Stock:
    symbol: str
    name: str
    industry: str
    start: date = date.min  # first and last trading day in the index
    end: date = date.max


@dataclass(frozen=True)
class _Entry:
    name: str
    industry: str
    start: date = date.min
    end: date = date.max


@dataclass(frozen=True)
class _File:
    schema: int
    status: Literal["VERIFIED", "SECONDARY", "UNVERIFIED"]
    as_of: date
    exchange: str
    sources: tuple[str, ...]
    stocks: dict[str, _Entry]
    missing: dict[str, str] = field(default_factory=dict)  # members without prices, and why


@dataclass(frozen=True)
class Universe:
    stocks: dict[str, Stock]
    status: str = "SECONDARY"
    missing: dict[str, str] = field(default_factory=dict)

    @classmethod
    def always(cls, symbols: Iterable[str], industry: str = "") -> Universe:
        """Every stock on every day, for invented prices and tests."""
        return cls({s: Stock(s, s, industry) for s in symbols})

    def on(self, day: date) -> list[str]:
        return [s.symbol for s in self.stocks.values() if s.start <= day <= s.end]

    def has(self, symbol: str, day: date) -> bool:
        s = self.stocks.get(symbol)
        return s is not None and s.start <= day <= s.end

    def industry(self, symbol: str) -> str:
        s = self.stocks.get(symbol)
        return s.industry if s else ""


def load_universe(path: Path) -> Universe:
    raw = read_yaml(path)
    stocks = {
        sym: {{"from": "start", "to": "end"}.get(k, k): v for k, v in dict(e).items()}
        for sym, e in dict(raw.get("stocks", {})).items()
    }
    f = build(_File, {**raw, "stocks": stocks}, path.name)
    if f.schema != 2 or f.exchange != "NSE":
        raise ConfigError(f"{path.name}: expected schema 2 for NSE")
    for sym, e in f.stocks.items():
        check_symbol(sym)
        if e.start > e.end:
            raise ConfigError(f"{path.name}: {sym} leaves before it joins")
    return Universe({s: Stock(s, e.name, e.industry, e.start, e.end) for s, e in f.stocks.items()}, f.status, f.missing)
