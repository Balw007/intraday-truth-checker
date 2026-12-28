"""Splits, bonuses, demergers and large dividends: what a share was worth before and after, and how the price provider
changed the prices before the event. From this the traded prices are rebuilt."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np

from truthchecker.core.errors import ConfigError
from truthchecker.core.settings import build, read_yaml


@dataclass(frozen=True)
class Provider:
    """What the provider did to every earlier price: price = (traded - minus) x scale, volume = traded x volume."""

    scale: float = 1.0
    minus: float = 0.0
    volume: float = 1.0


@dataclass(frozen=True)
class Action:
    date: date  # first trading day on the new footing
    kind: Literal["split", "bonus", "demerger", "dividend"]
    status: Literal["VERIFIED", "SECONDARY", "UNVERIFIED"]
    source: str
    provider: Provider = field(default_factory=Provider)
    shares: float = 1.0  # new shares for each old one
    keeps: float = 1.0  # part of the value that stays in the share
    rupees: float = 0.0
    what: str = ""

    def __post_init__(self) -> None:
        right = {
            "split": self.shares > 0 and self.shares != 1,
            "bonus": self.shares > 1,
            "demerger": 0 < self.keeps < 1,
            "dividend": self.rupees > 0,
        }
        p = self.provider
        if not right[self.kind] or p.scale <= 0 or p.volume <= 0 or p.minus < 0:
            raise ConfigError(f"the {self.kind} of {self.date} has impossible numbers")

    def footing(self, last_price: float) -> float:
        """Worth of one share after the event compared with before, given the last traded price before it."""
        if self.kind == "dividend":
            return 1 - self.rupees / last_price
        return self.keeps / self.shares


@dataclass(frozen=True)
class _File:
    schema: int
    checked_on: date
    provider: str
    stocks: dict[str, tuple[Action, ...]]
    explained_moves: dict[str, tuple[date, ...]] = field(default_factory=dict)
    explained_trading: dict[str, tuple[date, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class Actions:
    stocks: dict[str, tuple[Action, ...]]
    explained: dict[str, tuple[date, ...]] = field(default_factory=dict)
    explained_trading: dict[str, tuple[date, ...]] = field(default_factory=dict)

    @classmethod
    def none(cls, symbols: list[str]) -> Actions:
        """For invented prices: known stocks without any event."""
        return cls(dict.fromkeys(symbols, ()))

    def known(self, symbol: str) -> bool:
        """False if nobody has looked for events of this stock yet."""
        return symbol in self.stocks

    def of(self, symbol: str) -> tuple[Action, ...]:
        return self.stocks.get(symbol, ())

    def as_traded(self, symbol: str, days: np.ndarray, prices: np.ndarray, volume: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Prices (one row per day) and volumes as they were traded, from the provider's changed ones. The provider applied
        events in the order of time, so they are taken back in the opposite order. `days` are date ordinals."""
        px, vol = prices.astype(float), volume.astype(float)
        for a in sorted(self.of(symbol), key=lambda a: a.date, reverse=True):
            before = days < a.date.toordinal()
            px[before] = px[before] / a.provider.scale + a.provider.minus
            vol[before] = vol[before] / a.provider.volume
        return px, vol

    def footing(self, symbol: str, days: np.ndarray, last_price: np.ndarray) -> np.ndarray:
        """For each day the factor that puts its prices on the footing of the newest day. Two days are compared by the ratio
        of their factors, which only depends on events between them. `last_price` is each day's last traded price."""
        out = np.ones(len(days))
        for a in self.of(symbol):
            before = np.flatnonzero(days < a.date.toordinal())
            if len(before) and before[-1] + 1 < len(days):
                price = last_price[before[-1]]
                out[: before[-1] + 1] *= a.footing(price) if math.isfinite(price) else math.nan
        return out


def load_actions(path: Path) -> Actions:
    f = build(_File, read_yaml(path), path.name)
    if f.schema != 1:
        raise ConfigError(f"{path.name}: expected schema 1")
    for sym, events in f.stocks.items():
        if len({a.date for a in events}) != len(events):
            raise ConfigError(f"{path.name}: {sym} has two events on one day; combine them")
    return Actions(f.stocks, f.explained_moves, f.explained_trading)
