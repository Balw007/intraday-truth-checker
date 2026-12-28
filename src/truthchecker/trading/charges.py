"""Charges of an intraday round trip, exact to the paisa, at the rates of the trading day.

Prices and rates are whole numbers inside (paise, and billionths), so nothing is lost in binary fractions. Each item is
rounded half up to the paisa for the round trip.
"""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Literal

from truthchecker.core.errors import ConfigError
from truthchecker.core.settings import build, read_yaml

UNIT = 10**9
ITEMS = ("brokerage", "stt", "exchange", "sebi", "stamp", "gst")
NAMES = ("stt_sell", "txn_nse", "sebi", "stamp_buy", "gst", "gst_on_sebi_fee")
UNKNOWN = "unknown"
PLAN_AGE = timedelta(days=366)
USUAL = 5_000_000  # an order of Rs 50,000
DEARER = 1e-4  # part of the value by which a round trip may have become dearer before an old test means little

Status = Literal["VERIFIED", "SECONDARY"]


@dataclass(frozen=True)
class _Rate:
    start: date
    value: str
    status: Status
    check_by: date
    source: str
    note: str = ""


@dataclass(frozen=True)
class _File:
    schema: int
    checked_on: date
    rates: dict[str, tuple[_Rate, ...]]


@dataclass(frozen=True)
class Plan:
    title: str
    flat: str
    pct: str
    read_on: date
    source: str
    min: str = "0"


@dataclass(frozen=True)
class _Plans:
    schema: int
    plans: dict[str, Plan]


def _whole(text: str, unit: int, what: str) -> int:
    try:
        x = Decimal(text) * unit
    except InvalidOperation:
        raise ConfigError(f"{what}: {text!r} is not a number") from None
    if not x.is_finite() or x != int(x) or x < 0:
        raise ConfigError(f"{what}: {text!r} is negative or has too many decimals")
    return int(x)


@dataclass(frozen=True)
class DayRates:
    """All rates of one day in billionths, brokerage limits in billionths of a paisa."""

    stt: int
    exchange: int
    sebi: int
    stamp: int
    gst: int
    sebi_in_gst: int
    flat: int
    pct: int
    least: int

    def _order(self, value: int) -> int:
        return max(min(self.flat, self.pct * value), self.least) if value > 0 else 0

    def items(self, bought: int, sold: int) -> tuple[int, ...]:
        """Paise for each of ITEMS. `bought` and `sold` are the values of both legs in paise."""
        both = bought + sold
        brokerage = self._order(bought) + self._order(sold)
        exchange, sebi = self.exchange * both, self.sebi * both
        tax_base = brokerage + exchange + (sebi if self.sebi_in_gst else 0)
        half = UNIT // 2
        return (
            (brokerage + half) // UNIT,
            (self.stt * sold + half) // UNIT,
            (exchange + half) // UNIT,
            (sebi + half) // UNIT,
            (self.stamp * bought + half) // UNIT,
            (self.gst * tax_base + half * UNIT) // (UNIT * UNIT),
        )

    def total(self, bought: int, sold: int) -> int:
        return sum(self.items(bought, sold))

    def break_even(self, price: int, shares: int, side: int) -> int | None:
        """How many paise a share has to move in the direction of the trade until its charges are earned. None if it never can."""

        def net(move: int) -> int:
            first, last = price * shares, (price + side * move) * shares
            return last - first - self.total(first, last) if side > 0 else first - last - self.total(last, first)

        most = 10 * price if side > 0 else price
        move = bisect_left(range(most + 1), 0, key=net)
        return move if move <= most else None


@dataclass(frozen=True)
class Charges:
    rates: Mapping[str, tuple[_Rate, ...]]
    plans: Mapping[str, Plan]
    broker: str  # as named by the owner, or UNKNOWN
    plan: Plan  # the plan that is used
    _cache: dict[date, DayRates] = field(default_factory=dict, compare=False, repr=False)

    def _entry(self, name: str, day: date) -> _Rate:
        fits = [e for e in self.rates[name] if e.start <= day]
        if not fits:
            raise ConfigError(f"no {name} rate is known for {day}")
        return fits[-1]

    def on(self, day: date) -> DayRates:
        got = self._cache.get(day)
        if got is None:
            v = {n: _whole(self._entry(n, day).value, UNIT, n) for n in NAMES[:5]}
            got = DayRates(
                stt=v["stt_sell"], exchange=v["txn_nse"], sebi=v["sebi"], stamp=v["stamp_buy"], gst=v["gst"],
                sebi_in_gst=_whole(self._entry("gst_on_sebi_fee", day).value, 1, "gst_on_sebi_fee"),
                flat=_whole(self.plan.flat, 100 * UNIT, "flat"), pct=_whole(self.plan.pct, UNIT, "pct"),
                least=_whole(self.plan.min, 100 * UNIT, "min"),
            )  # fmt: skip
            self._cache[day] = got
        return got

    def of(self, broker: str) -> Charges:
        """The same rates with the plan of a broker. While he is unknown, the plan that is cheapest for a usual order."""
        if broker != UNKNOWN:
            if broker not in self.plans:
                raise ConfigError(f"unknown broker {broker!r}; known are {', '.join(self.plans)}")
            return Charges(self.rates, self.plans, broker, self.plans[broker])
        day = max(e.start for e in self.rates["txn_nse"])
        costs = {k: Charges(self.rates, self.plans, broker, p).on(day).total(USUAL, USUAL) for k, p in self.plans.items()}
        return Charges(self.rates, self.plans, broker, self.plans[min(costs, key=lambda k: (costs[k], self.plans[k].title))])

    def numbers(self, until: date) -> dict[str, object]:
        """Every number that changes a result up to this day. A rate that was only confirmed, or starts later, changes none."""
        rates: dict[str, list[tuple[date, int]]] = {}
        for n, es in self.rates.items():
            known = [(e.start, _whole(e.value, UNIT, n)) for e in es if e.start <= until]
            rates[n] = [x for k, x in enumerate(known) if k == 0 or x[1] != known[k - 1][1]]
        return {"rates": rates, "flat": self.plan.flat, "pct": self.plan.pct, "min": self.plan.min}

    def open_points(self, last: date, today: date) -> list[str]:
        """What stands between these charges and a positive verdict. `last`: the last day that was tested. A verdict is about trading
        from now on, so the rates of today have to be known, and they must not be higher than those the test was made with."""
        out = []
        for n in NAMES:
            newest = self._entry(n, today)
            if newest.check_by < today:
                out.append(f"the rate {n} should have been checked again by {newest.check_by}")
        then, now = (self.on(d).total(USUAL, USUAL) for d in (last, max(last, today)))
        if now - then > DEARER * USUAL:
            up = f"from Rs {then / 100:.0f} to Rs {now / 100:.0f} on Rs {USUAL / 100:,.0f}"
            out.append(f"charges have gone up since the days of this test, {up}, so its results are too good")
        if self.broker == UNKNOWN:
            out.append(f"your broker is not known; the cheapest plan ({self.plan.title}) was used")
        elif self.plan.read_on + PLAN_AGE < today:
            out.append(f"the plan of {self.plan.title} was read on {self.plan.read_on} and should be checked again")
        return out

    def second_hand(self, first: date, last: date) -> list[str]:
        """Rates used in the period that were not read at the exchange or regulator. Named in every report."""
        out = []
        for n in NAMES:
            used = [
                e
                for i, e in enumerate(self.rates[n])
                if e.start <= last and (i + 1 == len(self.rates[n]) or self.rates[n][i + 1].start > first)
            ]
            if any(e.status != "VERIFIED" for e in used):
                out.append(n)
        return out


def load_charges(config: Path, broker: str = UNKNOWN) -> Charges:
    raw = read_yaml(config / "charges.yaml")
    rates = {
        n: [{("start" if k == "from" else k): v for k, v in dict(e).items()} for e in es]
        for n, es in dict(raw.get("rates", {})).items()
    }
    f = build(_File, {**raw, "rates": rates}, "charges.yaml")
    if f.schema != 2 or set(f.rates) != set(NAMES):
        raise ConfigError(f"charges.yaml: expected schema 2 with exactly {', '.join(NAMES)}")
    for n, es in f.rates.items():
        if not es or [e.start for e in es] != sorted({e.start for e in es}):
            raise ConfigError(f"charges.yaml: the dates of {n} must rise")
        for e in es:
            _whole(e.value, UNIT, n)
    p = build(_Plans, read_yaml(config / "brokerage.yaml"), "brokerage.yaml")
    return Charges(f.rates, p.plans, UNKNOWN, next(iter(p.plans.values()))).of(broker)
