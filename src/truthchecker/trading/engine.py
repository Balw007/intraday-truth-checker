"""One account on one day, bar by bar. Research, live trading with pretend money and the predictor all use this and nothing else.

Rules
  * A signal is seen at the close of its bar. The order is written then: shares, limit, stop and target never change afterwards.
  * It fills at the first price of the next bar, or a minute later where that price is known, plus the cost of a market order. No
    fill if the price has moved more than the allowed distance from the signal price in either direction, if nothing was traded in the
    bar, or if the bar cannot be trusted.
  * Within a bar: exits that are due at its first price, then waiting orders, best rank first; then stops; then targets; then the
    account is valued; then new signals.
  * If a bar touches stop and target, the stop counts and the trade is marked doubtful. `target_first` turns that round, to see
    whether it matters.
  * A target must be traded through, costs nothing, and cannot fill in the bar of the entry or by a lone print far from all other
    prices of its bar. Such a print does trigger a stop. A price that jumps over a stop fills at the jump.
  * That a bar is faulty shows when it is over, so an order may fill at its first price; such a trade is closed at that same price.
  * After a fault in a stock's prices nothing new is started in it. What is open is closed at the last price that could be trusted,
    at the highest cost of the day so far, and marked as doubtful.
  * No new trade when a price has moved 9% since the day before: at 10% the exchange stops trading in the stock.
  * Everything is closed at the first price at or after square-off. Nothing is held overnight.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import numpy as np

from truthchecker.core.errors import DataError
from truthchecker.core.sessions import SLOTS
from truthchecker.data.raw import Floats, Ints
from truthchecker.data.tables import Tables
from truthchecker.trading.charges import ITEMS, Charges, DayRates
from truthchecker.trading.fills import Costs

COLUMNS = ("stock", "day", "bar", "side", "price", "stop", "target", "leave_after", "hold", "rank")
NEVER = SLOTS  # an exit condition that does not come true
FAR = 1.4  # no price rises this far within a day; used for an upper end of the charges
NO_STOP_CHASE = 0.01  # without a stop an order may fill up to 1% away from the signal price

STOP, TARGET, CONDITION, TIME, SQUARE_OFF, LOSS_STOP, FAULT, NO_PRICE = (
    "stop", "target", "condition", "time", "square-off", "daily loss", "price fault", "no more prices",
)  # fmt: skip


@dataclass(frozen=True)
class Signals:
    """Signals of one variant, in the order of day and bar. Prices in rupees, NaN where there is none."""

    stock: Ints
    day: Ints
    bar: Ints
    side: Ints  # 1 long, -1 short
    price: Floats
    stop: Floats
    target: Floats
    leave_after: Ints  # bar at whose close the exit condition first holds, NEVER if it does not
    hold: Ints  # most bars to stay in, NEVER for no limit
    rank: Floats
    chase: float = 0.5  # how far the price may run before the fill, as a part of the distance to the stop

    def __len__(self) -> int:
        return len(self.stock)

    def __post_init__(self) -> None:
        n = len(self.stock)
        for k in COLUMNS:
            if len(getattr(self, k)) != n:
                raise DataError(f"signals: {k} has another length")
        if n and (
            np.any(np.diff(self.day * SLOTS + self.bar) < 0)
            or not np.isfinite(self.price).all()
            or not np.isfinite(self.rank).all()
        ):
            raise DataError("signals must be in the order of time, with finite prices and ranks")
        if not np.isin(self.side, (1, -1)).all():
            raise DataError("signals: side must be 1 or -1")

    def take(self, keep: Ints) -> Signals:
        cut = {k: getattr(self, k)[keep] for k in COLUMNS}
        return replace(self, **cut)

    def collar(self) -> Floats:
        """How far from the signal price the order may still fill, in rupees."""
        return np.where(np.isfinite(self.stop), self.chase * np.abs(self.price - self.stop), NO_STOP_CHASE * self.price)


@dataclass(frozen=True)
class Limits:
    """What the account may do, in rupees. It starts every day with `capital` and never borrows."""

    capital: float
    per_stock: float
    per_industry: float
    per_side: float
    max_positions: int
    max_trades: int
    daily_loss: float
    risk_per_trade: float | None = None  # most to lose at the stop, costs included

    @classmethod
    def alone(cls, order_value: float) -> Limits:
        """Every signal on its own, as if it were the only one."""
        big = float("inf")
        return cls(big, order_value, big, big, 10**9, 10**9, big)


@dataclass(frozen=True)
class Decided:
    """What an account has decided so far on a running day. When the day is worked out again, this stands, whatever has come to light
    since: the orders were sent."""

    bars: int  # everything before this bar is decided
    orders: Mapping[tuple[int, int], int]  # (bar, stock): shares
    refused: Mapping[tuple[int, int], str]  # (bar, stock): why there was no order
    stopped: int | None  # bar at whose close the daily loss was noticed
    known: Ints | None = None  # (stock) how many bars have come; an order keeps its money until its bar is there


class Trade(NamedTuple):
    signal: int  # number of the signal
    stock: int
    day: int
    side: int
    shares: int
    entry_bar: int
    exit_bar: int
    entry_price: float  # simulated fills
    exit_price: float
    entry_expected: float  # prices before costs
    exit_expected: float
    charges: tuple[int, ...]  # paise, in the order of ITEMS
    reason: str
    doubtful: bool

    @property
    def price_result(self) -> float:
        """Rupees before any cost."""
        return (self.exit_expected - self.entry_expected) * self.side * self.shares

    @property
    def slippage(self) -> float:
        return self.price_result - (self.exit_price - self.entry_price) * self.side * self.shares

    @property
    def net(self) -> float:
        return (self.exit_price - self.entry_price) * self.side * self.shares - sum(self.charges) / 100

    @property
    def value(self) -> float:
        return self.entry_price * self.shares


@dataclass
class Position:
    signal: int
    stock: int
    side: int
    shares: int
    entry_bar: int
    paise: int  # price paid or received per share
    expected: float
    stop: float
    target: float
    leave_after: int
    hold: int
    dear: float  # rupees: more than any charges of this trade

    @property
    def value(self) -> float:
        return self.paise * self.shares / 100


@dataclass
class Order:
    signal: int
    stock: int
    side: int
    shares: int
    price: float  # signal price
    collar: float
    stop: float
    target: float
    leave_after: int
    hold: int

    @property
    def reserved(self) -> float:
        return self.shares * (self.price + self.collar)


class Bars:
    """Prices and costs of one stock on one day as plain lists, which are much faster to read one by one."""

    __slots__ = (
        "before",
        "close",
        "enter",
        "fault",
        "high",
        "late_high",
        "late_low",
        "late_open",
        "leave",
        "lone",
        "low",
        "open",
        "room",
        "stop",
        "tick",
        "volume",
    )

    def __init__(self, t: Tables, c: Costs, stock: int, day: int):
        self.open: list[float] = t.open[stock, day].tolist()
        self.high: list[float] = t.high[stock, day].tolist()
        self.low: list[float] = t.low[stock, day].tolist()
        self.close: list[float] = t.close[stock, day].tolist()
        self.volume: list[float] = t.volume[stock, day].tolist()
        self.enter: list[float] = c.enter[stock, day].tolist()
        self.leave: list[float] = c.leave[stock, day].tolist()
        self.stop: list[float] = c.stop[stock, day].tolist()
        self.room: list[float] = c.room[stock, day].tolist()
        self.lone: list[int] = c.lone[stock, day].tolist()
        self.fault = int(t.fault[stock, day])
        self.tick = float(t.tick[stock, day])
        self.before = float(t.before[stock, day])
        late = t.late
        self.late_open: list[float] | None = late.open[stock, day].tolist() if late else None
        self.late_high: list[float] | None = late.high[stock, day].tolist() if late else None
        self.late_low: list[float] | None = late.low[stock, day].tolist() if late else None

    def traded(self, b: int) -> bool:
        return self.volume[b] > 0 and self.open[b] == self.open[b]  # NaN is not equal to itself


Log = Callable[[int, str, int, int, str], None]  # bar, kind, signal, stock, detail


class Session:
    """The account during one day. `opens`, `inside` and `decide` are called once per bar, in this order."""

    def __init__(
        self,
        bars: Callable[[int], Bars],
        industry: Sequence[str],
        limits: Limits,
        rates: DayRates,
        costs: Costs,
        day: int,
        flat_bar: int,
        target_first: bool = False,
        log: Log | None = None,
        decided: Decided | None = None,
    ):
        self.bars, self.industry, self.limits, self.rates, self.costs = bars, industry, limits, rates, costs
        self.day, self.flat_bar, self.target_first, self.log, self.decided = day, flat_bar, target_first, log, decided
        self.single = limits.capital != float("inf")  # one position per stock in a real account
        self.positions: list[Position] = []
        self.orders: list[Order] = []
        self.trades: list[Trade] = []
        self.refused: dict[str, int] = {}
        self.entries = 0
        self.realised = 0.0
        self.stopped_at: int | None = None  # bar at whose close the daily loss was reached
        self.most_used = 0.0
        self.short_of_money = False

    # --- the three steps of a bar ----------------------------------------------------------------

    def _remember_stop(self, b: int) -> None:
        """A stop on record holds, also if nothing is open any more at that bar in the light of prices that came later."""
        if (
            self.decided is not None
            and self.decided.stopped is not None
            and self.stopped_at is None
            and b >= self.decided.stopped
        ):
            self.stopped_at = self.decided.stopped
            self._note(self.stopped_at, "stopped", -1, -1, "daily loss reached")

    def opens(self, b: int) -> None:
        self._remember_stop(b - 1)
        for p in list(self.positions):
            x = self.bars(p.stock)
            if b >= x.fault:
                self._close(p, b, self._last_good(p, b), self._dearest(x, b), FAULT, doubtful=True)
                continue
            if not x.traded(b):
                continue
            o, (late, cost) = x.open[b], self._late(x, b)
            if b >= self.flat_bar:
                self._close(p, b, o, x.leave[b], SQUARE_OFF)
            elif self.stopped_at is not None and b > self.stopped_at and late == late:
                self._close(p, b, late, cost, LOSS_STOP)
            elif b > p.leave_after and late == late:
                self._close(p, b, late, cost, CONDITION)
            elif b - p.entry_bar >= p.hold:
                self._close(p, b, o, x.leave[b], TIME)
        waiting, self.orders = self.orders, []
        for w in waiting:
            if self.decided is not None and self.decided.known is not None and b >= self.decided.known[w.stock]:
                self.orders.append(w)  # nobody knows yet whether it was filled
                continue
            why = self._fill(w, b)
            if why:
                self._refuse(b, w.signal, w.stock, why, "unfilled")

    def inside(self, b: int) -> None:
        for p in list(self.positions):
            x = self.bars(p.stock)
            if b >= x.fault or not x.traded(b):
                continue
            entry = b == p.entry_bar
            if entry and x.late_low is not None and x.late_high is not None and x.late_low[b] == x.late_low[b]:
                low, high, first = x.late_low[b], x.late_high[b], p.expected
            else:
                low, high, first = x.low[b], x.high[b], p.expected if entry else x.open[b]
            stop = target = False
            if p.stop == p.stop:
                stop = low <= p.stop if p.side > 0 else high >= p.stop
            if p.target == p.target and not entry and not x.lone[b] & (1 if p.side > 0 else 2):
                through = max(x.tick, self.costs.target_through * p.target) if self.costs.target_through else 0.0
                target = high >= p.target + through - 1e-9 if p.side > 0 else low <= p.target - through + 1e-9
            if target and (self.target_first or not stop):
                self._close(p, b, p.target, 0.0, TARGET, doubtful=stop)
            elif stop:
                price, far = (min(first, p.stop), low) if p.side > 0 else (max(first, p.stop), high)
                cost = max(x.stop[b], self.costs.stop_share_to_extreme * abs(price - far) / price)
                self._close(p, b, price, cost, STOP, doubtful=target)
        self._remember_stop(b)
        if self.decided is not None and b < self.decided.bars:
            return
        most = self.limits.daily_loss
        watched = most != float("inf") and self.stopped_at is None and (self.positions or self.trades)
        if watched and not self._surely_above(b, -most) and self.realised + self._unrealised(b) <= -most:
            self.stopped_at = b
            self._note(b, "stopped", -1, -1, "daily loss reached")

    def decide(self, b: int, found: Sequence[tuple[int, int, int, float, float, float, float, int, int]]) -> None:
        """`found`: signals of this bar, best first, as (number, stock, side, price, collar, stop, target, leave_after, hold)."""
        self._remember_stop(b)
        old = self.decided if self.decided is not None and b < self.decided.bars else None
        for number, stock, side, price, collar, stop, target, leave_after, hold in found:
            if old is None:
                why, shares = self._size(b, stock, side, price, collar, stop, target)
            else:
                why, shares = old.refused.get((b, stock), "it only showed later"), old.orders.get((b, stock), 0)
            if shares <= 0:
                self._refuse(b, number, stock, why, "refused")
                continue
            self.orders.append(Order(number, stock, side, shares, price, collar, stop, target, leave_after, hold))
            self._note(b, "order", number, stock, f"{shares}")

    def finish(self) -> None:
        """After the last bar. A position whose stock had no more prices is closed at its last known one."""
        for w in self.orders:
            self._refuse(SLOTS - 1, w.signal, w.stock, "the day was over", "unfilled")
        self.orders = []
        for p in list(self.positions):
            self._close(
                p, SLOTS - 1, self._last_good(p, SLOTS), self._dearest(self.bars(p.stock), SLOTS - 1), NO_PRICE, doubtful=True
            )

    # --- parts -----------------------------------------------------------------------------------

    def _late(self, x: Bars, b: int) -> tuple[float, float]:
        """Price and cost of an order that is only written now. Where one-minute prices are known, the price is NaN if nothing was
        traded after the first minute."""
        return (x.open[b] if x.late_open is None else x.late_open[b]), x.enter[b]

    def _last_good(self, p: Position, b: int) -> float:
        """Last price of a position before bar b that can be trusted."""
        x = self.bars(p.stock)
        known = (x.close[k] for k in range(min(b, x.fault) - 1, p.entry_bar - 1, -1) if x.close[k] == x.close[k])
        return next(known, p.expected)

    def _dearest(self, x: Bars, b: int) -> float:
        """Highest cost of the day so far, for bars whose own cost is not known."""
        return max((c for c in x.stop[: b + 1] if c == c), default=0.005)

    def _fill(self, w: Order, b: int) -> str:
        """Empty if the order filled, otherwise the reason why not."""
        x = self.bars(w.stock)
        if self.stopped_at is not None:
            return "trading had stopped for the day"
        if b >= self.flat_bar:
            return "too late in the day"
        if b > x.fault:
            return "the prices cannot be trusted"
        if not x.traded(b):
            return "nothing was traded"
        price, cost = self._late(x, b)
        if price != price:
            return "nothing was traded"
        if cost != cost:
            return "the cost is not known"
        if x.before != x.before:
            return "the last price of the day before is not known"
        if abs(price / x.before - 1) >= self.costs.band:
            return "the price is close to the exchange's daily limit"
        fill = price * (1 + w.side * cost)
        if (fill - w.price) * w.side > w.collar + 1e-9 or (w.price - price) * w.side > w.collar + 1e-9:
            return "the price moved too far before the fill"
        paise = round(fill * 100)
        a = paise * w.shares
        z = int(a * FAR * 1.15)  # slippage included
        dear = max(self.rates.total(a, z), self.rates.total(z, a)) / 100 + 0.01 * w.shares
        self.positions.append(
            Position(w.signal, w.stock, w.side, w.shares, b, paise, price, w.stop, w.target, w.leave_after, w.hold, dear)
        )
        self.entries += 1
        used = sum(p.value for p in self.positions)
        self.most_used = max(self.most_used, used)
        self._note(b, "filled", w.signal, w.stock, f"{w.shares} at {paise / 100:.2f}")
        return ""

    def _close(self, p: Position, b: int, price: float, cost: float, reason: str, doubtful: bool = False) -> None:
        if cost != cost:
            cost = self._dearest(self.bars(p.stock), b)
        paise = max(round(price * (1 - p.side * cost) * 100), 1)
        a, z = p.paise * p.shares, paise * p.shares
        items = self.rates.items(a, z) if p.side > 0 else self.rates.items(z, a)
        t = Trade(p.signal, p.stock, self.day, p.side, p.shares, p.entry_bar, b, p.paise / 100, paise / 100, p.expected, price, items,
                  reason, doubtful)  # fmt: skip
        self.trades.append(t)
        self.realised += t.net
        self.positions.remove(p)
        self._note(b, "closed", p.signal, p.stock, f"{reason} at {paise / 100:.2f}, net {t.net:.2f}")

    def _surely_above(self, b: int, floor: float) -> bool:
        """Quick look: closing everything now would leave more than `floor` even with the charges of a far higher price. It only saves
        the exact sum on ordinary bars; whenever it is not sure, the exact sum decides."""
        total = self.realised
        for p in self.positions:
            x = self.bars(p.stock)
            c, cost = x.close[b], x.leave[b]
            if c != c or cost != cost or c > FAR * p.expected:
                return False
            total += (c * (1 - p.side * cost) - p.paise / 100) * p.side * p.shares - p.dear
        return total > floor

    def _unrealised(self, b: int) -> float:
        """What closing everything at this bar's last price would bring, costs and charges included."""
        total = 0.0
        for p in self.positions:
            x = self.bars(p.stock)
            c = next((x.close[k] for k in range(b, -1, -1) if x.close[k] == x.close[k]), p.expected)
            cost = x.leave[b] if x.leave[b] == x.leave[b] else self._dearest(x, b)
            paise = round(c * (1 - p.side * cost) * 100)
            a, z = p.paise * p.shares, paise * p.shares
            total += ((z - a) * p.side - (self.rates.total(a, z) if p.side > 0 else self.rates.total(z, a))) / 100
        return total

    def _size(self, b: int, stock: int, side: int, price: float, collar: float, stop: float, target: float) -> tuple[str, int]:
        lim, x, n = self.limits, self.bars(stock), b + 1  # costs and room of the next bar only use what is known now
        if self.stopped_at is not None:
            return "trading had stopped for the day", 0
        if n >= min(self.flat_bar, SLOTS):
            return "too late in the day", 0
        if b >= x.fault:
            return "the prices cannot be trusted", 0
        if x.leave[n] != x.leave[n] or x.room[n] != x.room[n]:
            return "the cost is not known", 0
        if stop == stop and (price - stop) * side <= 0:
            return "the price is already past the stop", 0
        if target == target and (target - price) * side <= 0:
            return "the price is already past the target", 0
        worst = price + collar
        room = lim.per_stock
        if self.single:
            held = [(p.stock, p.side, p.value) for p in self.positions] + [(w.stock, w.side, w.reserved) for w in self.orders]
            if any(s == stock for s, _, _ in held):
                return "the stock is already held", 0
            if len(held) >= lim.max_positions or self.entries + len(self.orders) >= lim.max_trades:
                self.short_of_money = True
                return "enough positions or trades", 0
            used = sum(v for _, _, v in held)
            group = sum(v for s, _, v in held if self.industry[s] == self.industry[stock])
            same = sum(v for _, k, v in held if k == side)
            left = lim.capital + min(self.realised, 0.0)  # what was lost today cannot be used again
            free = min(left - used, lim.per_industry - group, lim.per_side - same)
            if free < room:
                self.short_of_money = True
                room = free
        shares = int(min(room, x.room[n]) / worst)
        if shares <= 0:
            if x.room[n] < worst:
                return "too little is traded in the stock", 0
            return ("one share is more than the order may be" if lim.per_stock < worst else "no money left"), 0
        if lim.risk_per_trade is not None:
            if stop != stop:
                return "the account needs a stop", 0
            shares = self._within_risk(shares, side, price + side * collar, stop, x.stop[n])
            if shares <= 0:
                return "one share would risk too much", 0
        return "", shares

    def _within_risk(self, most: int, side: int, limit: float, stop: float, cost: float) -> int:
        """Most shares whose loss at the stop, costs included, stays within the budget."""
        budget = self.limits.risk_per_trade or 0.0
        a = round(limit * 100)
        z = round(stop * (1 - side * cost) * 100)

        def loss(n: int) -> float:
            fees = self.rates.total(a * n, z * n) if side > 0 else self.rates.total(z * n, a * n)
            return ((a - z) * side * n + fees) / 100

        lo, hi = 0, most
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if loss(mid) <= budget:
                lo = mid
            else:
                hi = mid - 1
        return lo

    def _refuse(self, b: int, number: int, stock: int, why: str, kind: str) -> None:
        self.refused[why] = self.refused.get(why, 0) + 1
        self._note(b, kind, number, stock, why)

    def _note(self, b: int, kind: str, number: int, stock: int, detail: str) -> None:
        if self.log is not None:
            self.log(b, kind, number, stock, detail)


@dataclass
class Result:
    """What the account did over a period."""

    days: int
    trades: list[Trade] = field(default_factory=list)
    refused: dict[str, int] = field(default_factory=dict)
    most_used: float = 0.0  # most money in the market at one moment
    stopped_days: int = 0
    short_of_money: bool = False

    def net(self) -> Floats:
        out = np.zeros(self.days)
        for t in self.trades:
            out[t.day] += t.net
        return out

    def traded(self) -> Floats:
        """Rupees bought or sold short per day."""
        out = np.zeros(self.days)
        for t in self.trades:
            out[t.day] += t.value
        return out


def service_order(symbols: Sequence[str], ordinals: Ints, seed: int) -> Callable[[int, int], int]:
    """A fixed random order per day in which equal signals are served. It depends on names and dates only, not on positions in a
    table, so adding stocks changes nothing for the others."""
    names = [int.from_bytes(s.encode()[:16].ljust(16, b"\0")) % (2**61 - 1) for s in symbols]
    days = ordinals.tolist()

    def key(day: int, stock: int) -> int:
        h = (names[stock] * 0x9E3779B97F4A7C15 + days[day] * 0xC2B2AE3D27D4EB4F + seed * 0x165667B19E3779F9) & 0xFFFFFFFFFFFFFFFF
        h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9 & 0xFFFFFFFFFFFFFFFF
        h = (h ^ (h >> 27)) * 0x94D049BB133111EB & 0xFFFFFFFFFFFFFFFF
        return int(h ^ (h >> 31))

    return key


class _Orders:
    """Signals as lists, which are faster to go through one by one, and the order in which equal ones are served."""

    def __init__(self, t: Tables, signals: Signals, seed: int):
        self.key = service_order(t.symbols, t.ordinals, seed)
        self.stock, self.day, self.bar, self.rank = (getattr(signals, k).tolist() for k in ("stock", "day", "bar", "rank"))
        parts = [getattr(signals, k).tolist() for k in ("side", "price", "stop", "target", "leave_after", "hold")]
        side, price, stop, target, leave_after, hold = parts
        collar = signals.collar().tolist()
        n = range(len(signals))
        self.rows = list(zip(n, self.stock, side, price, collar, stop, target, leave_after, hold, strict=True))

    def at(self, a: int, z: int) -> list[tuple[int, int, int, float, float, float, float, int, int]]:
        """Signals a to z-1, which belong to one bar, best rank first."""
        return [self.rows[n] for n in sorted(range(a, z), key=lambda n: (-self.rank[n], self.key(self.day[n], self.stock[n])))]


def _play(ses: Session, orders: _Orders, a: int, z: int, until: int) -> None:
    """Bars 0 to until-1 of one day with signals a to z-1."""
    i, b, bar = a, orders.bar[a] if a < z else until, orders.bar
    while b < until:
        if ses.positions or ses.orders:
            ses.opens(b)
            ses.inside(b)
        if i < z and bar[i] == b:
            j = i
            while j < z and bar[j] == b:
                j += 1
            ses.decide(b, orders.at(i, j))
            i = j
        if not ses.positions and not ses.orders:
            if i >= z:
                break
            b = bar[i]
            continue
        b += 1


def _session(
    t: Tables, costs: Costs, charges: Charges, limits: Limits, d: int, flat_bar: int, target_first: bool, note: Log | None,
    decided: Decided | None = None,
) -> Session:  # fmt: skip
    cache: dict[int, Bars] = {}

    def bars(s: int) -> Bars:
        got = cache.get(s)
        if got is None:
            got = cache[s] = Bars(t, costs, s, d)
        return got

    return Session(bars, t.industry, limits, charges.on(t.days[d]), costs, d, flat_bar, target_first, note, decided)


def run(
    t: Tables,
    signals: Signals,
    costs: Costs,
    charges: Charges,
    limits: Limits,
    flat_bar: int,
    seed: int = 0,
    target_first: bool = False,
    log: Callable[[int, int, str, int, int, str], None] | None = None,
) -> Result:
    """Trade all signals day after day. The account starts each day with the same money."""
    out = Result(len(t.days))
    if not len(signals):
        return out
    orders = _Orders(t, signals, seed)
    edges = np.flatnonzero(np.r_[True, np.diff(signals.day) > 0, True]).tolist()
    for a, z in itertools.pairwise(edges):
        d = orders.day[a]
        note = (lambda b, k, n, s, x, d=d: log(d, b, k, n, s, x)) if log else None
        ses = _session(t, costs, charges, limits, d, flat_bar, target_first, note)
        _play(ses, orders, a, z, SLOTS)
        ses.finish()
        out.trades += ses.trades
        for why, n in ses.refused.items():
            out.refused[why] = out.refused.get(why, 0) + n
        out.most_used = max(out.most_used, ses.most_used)
        out.stopped_days += ses.stopped_at is not None
        out.short_of_money |= ses.short_of_money
    return out


def run_day(
    t: Tables,
    signals: Signals,
    costs: Costs,
    charges: Charges,
    limits: Limits,
    flat_bar: int,
    until: int,
    seed: int = 0,
    log: Log | None = None,
    decided: Decided | None = None,
) -> Session:
    """The last day of the tables up to bar until-1, while it is still running. What is open or waiting is in the session."""
    d = len(t.days) - 1
    if len(signals) and int(signals.day.min()) != d:
        raise DataError("only signals of the running day can be traded")
    ses = _session(t, costs, charges, limits, d, flat_bar, False, log, decided)
    _play(ses, _Orders(t, signals, seed), 0, len(signals), until)
    if until >= SLOTS:
        ses.finish()
    return ses


__all__ = [
    "ITEMS",
    "NEVER",
    "Bars",
    "Decided",
    "Limits",
    "Order",
    "Position",
    "Result",
    "Session",
    "Signals",
    "Trade",
    "run",
    "run_day",
    "service_order",
]
