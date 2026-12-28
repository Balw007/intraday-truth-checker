"""One running day: which signals there are, what the pretend accounts did with them. No clock and no network in here.

At every step the whole day is worked out again from its first bar with the same engine as in research. That way a restart in the
middle of a day changes nothing, and live and research cannot drift apart. The only difference is what was known when:
  * An order counts only if its bar was complete within 55 seconds, so that the price a minute later could really have been had.
  * What was decided stands. If a price comes late, it cannot change an order that was sent, nor add one afterwards.
  * An exit condition is noticed at the first bar of the share that came in time after it was met.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from datetime import date
from typing import Any

import numpy as np

from truthchecker.core.actions import Actions
from truthchecker.core.sessions import BAR_MIN, OPEN_MIN, SLOTS, Calendar
from truthchecker.core.settings import build, show_clock
from truthchecker.core.ticks import Ticks
from truthchecker.core.universe import Universe
from truthchecker.data.checks import coarse_days
from truthchecker.data.raw import PRICES, Bools, Floats, Ints, Raw, joined
from truthchecker.data.tables import Tables, build_tables, five_from_one
from truthchecker.rules.series import TableSeries
from truthchecker.rules.spec import Strategy
from truthchecker.trading.charges import ITEMS, Charges
from truthchecker.trading.engine import NEVER, Decided, Limits, Session, run_day
from truthchecker.trading.fills import FillSettings, measure

SLOW = 55.0  # seconds after the end of a bar
OBSERVATION, FORWARD = "observation", "forward test"
LATE, OFF = "the price came too late", "the program was not running"


@dataclass(frozen=True)
class Pretend:
    """A pretend account: one rule with fixed settings and the usual capital."""

    id: str
    title: str
    status: str
    rule: Strategy
    values: Mapping[str, float]


@dataclass(frozen=True)
class World:
    """What does not change during the day."""

    calendar: Calendar
    universe: Universe
    actions: Actions
    ticks: Ticks
    charges: Charges
    fills: FillSettings
    limits: Limits
    flat_bar: int
    seed: int

    def terms(self) -> dict[str, Any]:
        """Every setting that decides what a day brings. They go on record with the day, so that it can be worked out again."""
        fills = {**asdict(self.fills), "fixed_on": self.fills.fixed_on.isoformat()}
        return {
            "broker": self.charges.broker,
            "fills": fills,
            "limits": asdict(self.limits),
            "flat_bar": self.flat_bar,
            "seed": self.seed,
        }

    def under(self, terms: Mapping[str, Any]) -> World:
        """The same world with the settings that are on record."""
        fills = {**terms["fills"], "fixed_on": date.fromisoformat(terms["fills"]["fixed_on"])}
        return replace(self, charges=self.charges.of(terms["broker"]), fills=build(FillSettings, fills, "fills on record"),
                       limits=Limits(**terms["limits"]), flat_bar=terms["flat_bar"], seed=terms["seed"])  # fmt: skip


@dataclass
class AccountDay:
    """The state of one account after a step."""

    session: Session
    events: list[dict[str, Any]] = field(default_factory=list)


def day_tables(world: World, history: Mapping[str, Raw], minutes: Mapping[str, Raw], first: date, today: date) -> Tables:
    """History in five-minute bars plus the running day from its one-minute bars. The price a minute after each bar's start is known
    for the running day only, which is the only one that is traded here."""
    raws, late = {}, {}
    for sym, old in history.items():
        old = old.between(first, date.fromordinal(today.toordinal() - 1))
        new, second = five_from_one(minutes[sym]) if sym in minutes and len(minutes[sym]) else (None, None)
        raws[sym] = old if new is None else joined(old, new)
        blank = np.full(len(old), np.nan)
        late[sym] = {k: blank if second is None else np.concatenate([blank, second[k]]) for k in ("open", "high", "low")}
    return build_tables(raws, world.calendar, world.universe, world.actions, world.ticks, first, today, late, live=True)


def step(
    world: World, t: Tables, accounts: Sequence[Pretend], in_time: Bools, off: Bools, bars: int, blocked: Sequence[str] = (),
    decided: Mapping[str, Decided] | None = None,
) -> dict[str, AccountDay]:  # fmt: skip
    """Everything the accounts did in the first `bars` bars of the last day of `t`.

    in_time    (stock, bar) whether the bar was complete soon enough to act on it
    off        (bar) whether the program was not running then
    blocked    stocks whose prices nobody can trust today
    decided    what each account has on record already"""
    in_time = in_time & ~np.isin(np.array(t.symbols), list(blocked))[:, None]
    s, costs = TableSeries(t, in_time), measure(t, world.fills, world.limits.per_stock)
    allowed = np.zeros(t.fault.shape, bool)
    d = len(t.days) - 1
    allowed[:, d] = [sym not in blocked and not coarse_days(t, i)[d] for i, sym in enumerate(t.symbols)]
    noticed = _next_in_time(in_time)
    out = {}
    for a in accounts:
        signals, dropped = a.rule.signals(s, a.values, allowed)
        signals = replace(signals, leave_after=noticed[signals.stock, signals.leave_after])
        ok = in_time[signals.stock, signals.bar]
        events: list[dict[str, Any]] = []

        def note(b: int, kind: str, number: int, stock: int, detail: str, events: list[dict[str, Any]] = events) -> None:
            events.append({"bar": b, "what": kind, "stock": t.symbols[stock] if stock >= 0 else "", "detail": detail})

        ses = run_day(
            t, signals.take(np.flatnonzero(ok)), costs, world.charges, world.limits, world.flat_bar, bars, world.seed, note,
            (decided or {}).get(a.id),
        )  # fmt: skip
        for k in np.flatnonzero(~ok).tolist():
            why = OFF if off[signals.bar[k]] else LATE
            ses.refused[why] = ses.refused.get(why, 0) + 1
            note(int(signals.bar[k]), "missed", k, int(signals.stock[k]), why)
        for why, n in dropped.items():
            ses.refused[why] = n
        out[a.id] = AccountDay(ses, sorted(events, key=lambda e: e["bar"]))
    return out


def _next_in_time(in_time: Bools) -> Ints:
    """(stock, bar) -> the first bar from there on that came in time, NEVER if none did. One more column answers for NEVER itself."""
    out = np.full((len(in_time), SLOTS + 1), NEVER, dtype=np.int64)
    for b in range(SLOTS - 1, -1, -1):
        out[:, b] = np.where(in_time[:, b], b, out[:, b + 1])
    return out


def decisions(events: Sequence[Mapping[str, Any]], symbols: Sequence[str], bars: int, known: Ints | None = None) -> Decided:
    """What an account has decided before bar `bars`, read from its events on record. `known`: how many bars of each share are there."""
    at = {s: i for i, s in enumerate(symbols)}
    orders, refused, stopped = {}, {}, None
    for e in events:
        if e["bar"] < bars and e["what"] == "order":
            orders[e["bar"], at[e["stock"]]] = int(e["detail"])
        elif e["bar"] < bars and e["what"] == "refused":
            refused[e["bar"], at[e["stock"]]] = str(e["detail"])
        elif e["bar"] < bars and e["what"] == "stopped":
            stopped = int(e["bar"])
    return Decided(bars, orders, refused, stopped, known)


def assumed_delay(world: World, t: Tables) -> Floats:
    """What the tests without minute prices add for the minute between a signal and its order: (stock, bar) of the last day, as a part
    of the price. Live the price a minute later is known, so the two can be compared."""
    d, value = len(t.days) - 1, world.limits.per_stock
    known, guessed = (measure(x, world.fills, value).enter[:, d] for x in (t, replace(t, late=None)))
    return guessed - known


def picture(t: Tables, a: Pretend, day: AccountDay, bars: int, capital: float, delay: Floats | None = None) -> dict[str, Any]:
    """One account for the screen and for the record, in rupees."""
    ses, d = day.session, len(t.days) - 1
    last = np.array([_last(t.close[i, d, :bars]) for i in range(len(t.symbols))])
    trades = [
        {"stock": t.symbols[x.stock], "side": "buy" if x.side > 0 else "sell short", "shares": x.shares, "from": _time(x.entry_bar), "to": _time(x.exit_bar),
         "expected": x.entry_expected, "entry": x.entry_price, "exit_expected": x.exit_expected, "exit": x.exit_price, "reason": x.reason,
         "before_costs": round(x.price_result, 2), "slippage": round(x.slippage, 2),
         "charges": {k: v / 100 for k, v in zip(ITEMS, x.charges, strict=True)}, "net": round(x.net, 2), "doubtful": x.doubtful,
         "bar_open": _none(t.open[x.stock, d, x.entry_bar]),
         "delay_assumed": None if delay is None else _none(delay[x.stock, x.entry_bar])}
        for x in ses.trades
    ]  # fmt: skip
    held: list[dict[str, Any]] = [
        {"stock": t.symbols[p.stock], "side": "buy" if p.side > 0 else "sell short", "shares": p.shares, "from": _time(p.entry_bar), "entry": p.paise / 100,
         "stop": _none(p.stop), "target": _none(p.target), "last": _none(last[p.stock]),
         "now": _none(round((last[p.stock] - p.paise / 100) * p.side * p.shares, 2))}
        for p in ses.positions
    ]  # fmt: skip
    waiting = [
        {"stock": t.symbols[w.stock], "side": "buy" if w.side > 0 else "sell short", "shares": w.shares, "price": w.price, "stop": _none(w.stop),
         "target": _none(w.target), "since": _time(bars)}
        for w in ses.orders
    ]  # fmt: skip
    return {
        "id": a.id, "title": a.title, "status": a.status, "values": dict(a.values), "trades": trades, "held": held, "waiting": waiting,
        "net": round(sum(x.net for x in ses.trades), 2), "open_now": round(sum(h["now"] or 0 for h in held), 2), "capital": capital,
        "refused": dict(ses.refused), "stopped": ses.stopped_at is not None,
    }  # fmt: skip


def _time(bar: int) -> str:
    return show_clock(OPEN_MIN + BAR_MIN * bar)


def _none(x: float) -> float | None:
    return float(x) if np.isfinite(x) else None


def _last(x: Floats) -> float:
    known = x[np.isfinite(x)]
    return float(known[-1]) if len(known) else float("nan")


__all__ = [
    "FORWARD",
    "LATE",
    "OBSERVATION",
    "OFF",
    "PRICES",
    "SLOTS",
    "SLOW",
    "AccountDay",
    "Pretend",
    "World",
    "assumed_delay",
    "day_tables",
    "picture",
    "step",
]
