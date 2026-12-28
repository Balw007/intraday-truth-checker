"""The trading engine: every rule on hand-made bars, then whole invented markets against an independent calculation."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from truthchecker.core.sessions import SLOTS, Calendar
from truthchecker.data.markets import invent
from truthchecker.data.tables import NO_FAULT, Late, Tables
from truthchecker.trading.charges import Charges, load_charges
from truthchecker.trading.engine import NEVER, Limits, Signals, Trade, run
from truthchecker.trading.fills import Costs, load_fills, measure

FLAT = 69  # 15:00
NAN = float("nan")


def tables(bars: dict[int, tuple[float, float, float, float]], stocks: int = 1, base: float = 100.0) -> Tables:
    """One day. All bars stand still at `base` except those given as open, high, low, close."""
    px = np.full((4, stocks, 1, SLOTS), base)
    for b, values in bars.items():
        px[:, :, 0, b] = np.array(values)[:, None]
    one = np.ones((stocks, 1))
    return Tables(
        (date(2026, 1, 5),), tuple(f"S{i}" for i in range(stocks)), tuple("AB"[i % 2] for i in range(stocks)), *px,
        volume=np.full((stocks, 1, SLOTS), 1e6), fault=np.full((stocks, 1), NO_FAULT), before=one * base, footing=one,
        member=one > 0, tick=one * 0.05, step=one * 0.05, trading=np.ones((1, SLOTS), bool),
    )  # fmt: skip


def costs(
    t: Tables, enter: float = 0.0, leave: float = 0.0, stop: float = 0.0, extreme: float = 0.0, through: float = 0.0
) -> Costs:
    full, lone = np.ones_like(t.open), np.zeros(t.open.shape, np.int64)
    late = t.late is not None
    return Costs(full * enter, full * leave, full * stop, full * 1e12, np.ones(t.fault.shape), lone, late, extreme, through, 0.09)


def signal(bar: int = 10, side: int = 1, price: float = 100, stop: float = NAN, target: float = NAN, leave: int = NEVER, hold: int = NEVER,
           stock: int = 0, rank: float = 0.0, chase: float = 0.5) -> Signals:  # fmt: skip
    ints = [np.array([x]) for x in (stock, 0, bar, side)]
    return Signals(
        *ints,
        *(np.array([float(x)]) for x in (price, stop, target)),
        np.array([leave]),
        np.array([hold]),
        np.array([rank]),
        chase,
    )


def together(*signals: Signals) -> Signals:
    names = ("stock", "day", "bar", "side", "price", "stop", "target", "leave_after", "hold", "rank")
    whole = {k: np.concatenate([getattr(s, k) for s in signals]) for k in names}
    order = np.lexsort((whole["stock"], whole["bar"], whole["day"]))
    return Signals(*(whole[k][order] for k in names), signals[0].chase)


@pytest.fixture(scope="module")
def charges(config: Path) -> Charges:
    return load_charges(config, "zerodha")


def one(t: Tables, s: Signals, c: Costs, charges: Charges, **kw: object) -> Trade:
    r = run(t, s, c, charges, Limits.alone(10_000), FLAT, **kw)  # type: ignore[arg-type]
    assert len(r.trades) == 1, r.refused
    return r.trades[0]


def refused(t: Tables, s: Signals, c: Costs, charges: Charges, limits: Limits | None = None) -> list[str]:
    r = run(t, s, c, charges, limits or Limits.alone(10_000), FLAT)
    assert not r.trades
    return list(r.refused)


# --- single rules ----------------------------------------------------------------------------------------------------


def test_fills_at_the_next_first_price_never_at_the_signal(charges: Charges):
    t = tables({10: (100, 100, 100, 100), 11: (100.2, 100.2, 100.2, 100.2)})
    x = one(t, signal(), costs(t, enter=0.001), charges)
    assert (x.entry_bar, x.entry_expected, x.entry_price) == (11, 100.2, 100.3) and x.shares == 99  # 10,000 / limit 101
    assert (x.exit_bar, x.reason) == (FLAT, "square-off")


def test_costs_go_against_both_sides(charges: Charges):
    t = tables({})
    for side in (1, -1):
        x = one(t, signal(side=side), costs(t, enter=0.001, leave=0.002), charges)
        assert (
            x.price_result == 0
            and x.slippage == pytest.approx(0.3 * x.shares)
            and x.net == pytest.approx(-x.slippage - sum(x.charges) / 100)
        )


@pytest.mark.parametrize("opened, filled", [(101.0, True), (101.05, False), (99.0, True), (98.95, False)])
def test_no_fill_further_away_than_half_the_stop(charges: Charges, opened: float, filled: bool):
    """Signal 100, stop 98: from 99 to 101 is accepted, costs included."""
    t = tables({11: (opened, max(opened, 100), min(opened, 100), 100)})
    s = signal(stop=98)
    if filled:
        assert one(t, s, costs(t), charges).entry_price == opened
        assert opened < 100 or refused(t, s, costs(t, enter=0.0001), charges) == ["the price moved too far before the fill"]
    else:
        assert refused(t, s, costs(t), charges) == ["the price moved too far before the fill"]


def test_a_stop_in_the_bar_of_the_entry_counts_a_target_does_not(charges: Charges):
    t = tables({11: (100, 103, 97, 100)})
    assert one(t, signal(stop=98), costs(t), charges).exit_bar == 11
    assert one(t, signal(target=102), costs(t), charges).reason == "square-off"


@pytest.mark.parametrize("side, bar, price, reason", [
    (1, (99, 99, 97.5, 98), 98.0, "stop"), (1, (97, 99, 96, 98), 97.0, "stop"),  # touched, jumped over
    (-1, (101, 102.5, 101, 102), 102.0, "stop"), (-1, (103, 104, 102, 103), 103.0, "stop"),
])  # fmt: skip
def test_stops(charges: Charges, side: int, bar: tuple[float, float, float, float], price: float, reason: str):
    t = tables({20: bar})
    x = one(t, signal(side=side, stop=100 - 2 * side), costs(t), charges)
    assert (x.exit_bar, x.exit_price, x.reason) == (20, price, reason)


def test_a_stop_loses_a_tenth_of_the_way_to_the_extreme(charges: Charges):
    t = tables({20: (99, 99, 88, 98)})
    x = one(t, signal(stop=98), costs(t, stop=0.001, extreme=0.1), charges)
    assert x.exit_expected == 98 and x.exit_price == pytest.approx(97.0)


@pytest.mark.parametrize("high, reached", [(102.0, False), (102.04, False), (102.05, True)])
def test_a_target_must_be_traded_through(charges: Charges, high: float, reached: bool):
    t = tables({20: (101, high, 101, 101)})
    x = one(t, signal(target=102), costs(t, leave=0.01, through=2e-4), charges)
    assert (x.reason == "target") == reached
    if reached:
        assert x.exit_price == 102 and x.slippage == 0


@pytest.mark.parametrize(
    "side, mark, reason", [(1, 1, "square-off"), (1, 2, "target"), (-1, 2, "square-off"), (-1, 1, "target"), (1, 3, "square-off")]
)
def test_a_lone_print_fills_no_target_but_triggers_a_stop(charges: Charges, side: int, mark: int, reason: str):
    t = tables({20: (100, 103, 97, 100)})
    c = costs(t)
    lone = c.lone.copy()
    lone[0, 0, 20] = mark
    c = replace(c, lone=lone)
    assert one(t, signal(side=side, target=100 + 2 * side), c, charges).reason == reason
    assert one(t, signal(side=side, stop=100 - 2 * side), c, charges).reason == "stop"


def test_a_target_is_never_better_than_its_price(charges: Charges):
    t = tables({20: (105, 106, 104, 105)})
    assert one(t, signal(target=102), costs(t), charges).exit_price == 102


def test_stop_and_target_in_one_bar(charges: Charges):
    t = tables({20: (100, 103, 97, 100)})
    s = signal(stop=98, target=102)
    a, b = one(t, s, costs(t), charges), one(t, s, costs(t), charges, target_first=True)
    assert (a.reason, a.doubtful, b.reason, b.doubtful) == ("stop", True, "target", True)


def test_exits_on_a_condition_and_after_a_time(charges: Charges):
    t = tables({21: (100.5, 101, 100, 100.8), 31: (99.5, 100, 99, 99)})
    x = one(t, signal(leave=20), costs(t, enter=0.001, leave=0.05), charges)
    assert (x.exit_bar, x.exit_expected, x.reason) == (21, 100.5, "condition") and x.exit_price == pytest.approx(
        100.4
    )  # written late, like an entry
    x = one(t, signal(hold=20), costs(t), charges)
    assert (x.exit_bar, x.exit_price, x.reason) == (31, 99.5, "time")


def test_everything_ends_at_square_off(charges: Charges):
    t = tables({FLAT: (99, 120, 80, 100)})
    x = one(t, signal(bar=60, stop=90, target=110), costs(t), charges)
    assert (x.exit_bar, x.exit_price, x.reason) == (FLAT, 99, "square-off")
    assert refused(t, signal(bar=68), costs(t), charges) == ["too late in the day"]


def test_nothing_fills_where_nothing_was_traded(charges: Charges):
    t = tables({})
    v = t.volume.copy()
    v[0, 0, 11] = 0
    assert refused(replace(t, volume=v), signal(), costs(t), charges) == ["nothing was traded"]


def test_after_a_fault_nothing_starts_and_open_trades_end(charges: Charges):
    """Closed at the last price that could be trusted, at the highest cost so far. Neither the bad bar nor the next one is believed."""
    t = tables({19: (99, 99, 99, 99), 20: (50, 50, 50, 50), 21: (150, 150, 150, 150)})
    broken = replace(t, fault=np.array([[20]]))
    stop = np.full_like(t.open, 0.001)
    stop[0, 0, 15], stop[0, 0, 30] = 0.01, 0.05  # 5% comes later in the day and is not known yet
    x = one(broken, signal(stop=98), replace(costs(t), stop=stop), charges)
    assert (x.exit_bar, x.exit_expected, x.reason, x.doubtful) == (20, 99, "price fault", True) and x.exit_price == pytest.approx(
        98.01
    )
    assert refused(broken, signal(bar=20), costs(t), charges) == ["the prices cannot be trusted"]
    assert refused(broken, signal(bar=19), costs(t), charges) == ["the price is close to the exchange's daily limit"]


def test_a_fault_in_the_bar_of_the_fill_is_not_known_beforehand(charges: Charges):
    """Leaving the trade out would use what only shows at the end of the bar. It is closed at its own price and costs its costs."""
    t = tables({11: (100, 100, 96, 99)})
    x = one(replace(t, fault=np.array([[11]])), signal(stop=98), costs(t, stop=0.01), charges)
    assert (x.entry_bar, x.entry_price, x.exit_expected, x.reason, x.doubtful) == (11, 100, 100, "price fault", True)
    assert x.exit_price == pytest.approx(99)


def test_a_fault_in_one_stock_does_not_end_the_day_for_the_others(charges: Charges):
    """The bad price is not used to value the account either."""
    t = tables({}, stocks=3)
    px = t.close.copy()
    px[0, 0, 20] = 1.0
    broken = replace(t, close=px, low=np.minimum(t.low, px), fault=np.array([[20], [NO_FAULT], [NO_FAULT]]))
    r = run(broken, many(3), costs(t), charges, replace(ACCOUNT, per_industry=1e5, daily_loss=500), FLAT)
    assert r.stopped_days == 0 and [x.reason for x in r.trades] == ["price fault", "square-off", "square-off"]


def test_prices_that_end_are_closed_at_the_last_one(charges: Charges):
    t = tables({30: (99, 99, 99, 98.5)})
    cut = {k: getattr(t, k).copy() for k in ("open", "high", "low", "close", "volume")}
    for x in cut.values():
        x[:, :, 31:] = NAN
    r = one(replace(t, **cut, fault=np.array([[31]])), signal(), costs(t, stop=0.01), charges)
    assert (r.exit_bar, r.exit_expected, r.reason, r.doubtful) == (31, 98.5, "price fault", True) and r.exit_price < 98.5
    r = one(replace(t, **cut), signal(), costs(t, stop=0.01), charges)  # even without a mark
    assert (r.exit_expected, r.reason, r.doubtful) == (98.5, "no more prices", True)


def test_the_price_a_minute_later(charges: Charges):
    """Where one-minute history is known, the order meets that price, and only what happens afterwards counts."""
    t = tables({11: (100, 100.5, 95, 100)})
    late = Late(np.full_like(t.open, 100.4), np.full_like(t.open, 100.5), np.full_like(t.open, 100.2))
    x = one(replace(t, late=late), signal(stop=98), costs(replace(t, late=late), enter=0.001), charges)
    assert x.entry_expected == 100.4 and x.entry_price == pytest.approx(100.5) and x.reason == "square-off"


def test_with_minute_prices_nothing_fills_where_nothing_was_traded_after_the_first_minute(charges: Charges):
    t = tables({})
    x = np.full_like(t.open, 100.0)
    x[0, 0, 11] = x[0, 0, 21] = NAN
    t = replace(t, late=Late(x, x, x))
    assert refused(t, signal(bar=10), costs(t), charges) == ["nothing was traded"]
    assert one(t, signal(bar=12, leave=20), costs(t), charges).exit_bar == 22  # the exit waits for the next bar as well


def test_the_day_before_must_be_known(charges: Charges):
    t = tables({})
    assert refused(replace(t, before=np.array([[NAN]])), signal(), costs(t), charges) == [
        "the last price of the day before is not known"
    ]


def test_what_was_lost_today_cannot_be_used_again(charges: Charges):
    t = tables({21: (100, 100, 90, 90), 22: (90, 90, 90, 90)}, stocks=2)
    lim = replace(ACCOUNT, per_stock=1e5, per_industry=1e5, max_trades=9)
    s = together(signal(bar=10, stop=95, chase=0.001), signal(stock=1, bar=30, price=100, chase=0.001))
    a, b = run(t, s, costs(t), charges, lim, FLAT).trades
    assert a.net < -4900 and b.value <= 1e5 + a.net


@pytest.mark.parametrize("s, why", [
    (signal(stop=101), "the price is already past the stop"), (signal(target=99), "the price is already past the target"),
    (signal(side=-1, stop=99), "the price is already past the stop"), (signal(price=20_000), "one share is more than the order may be"),
])  # fmt: skip
def test_senseless_orders_are_refused_by_name(charges: Charges, s: Signals, why: str):
    t = tables({})
    assert refused(t, s, costs(t), charges) == [why]


@pytest.mark.parametrize("price, filled", [(108.9, True), (109.1, False), (91.1, True), (90.9, False)])
def test_no_new_trade_close_to_the_daily_limit(charges: Charges, price: float, filled: bool):
    t = tables(dict.fromkeys(range(5, SLOTS), (price, price, price, price)))
    s = signal(price=price)
    if filled:
        assert one(t, s, costs(t), charges).entry_price == price
    else:
        assert refused(t, s, costs(t), charges) == ["the price is close to the exchange's daily limit"]


def test_the_order_is_small_compared_with_the_trading_in_the_stock(charges: Charges):
    t = tables({})
    c = costs(t)
    assert run(t, signal(), replace(c, room=np.full_like(c.room, 5050)), charges, Limits.alone(1e5), FLAT).trades[0].shares == 50
    assert refused(t, signal(), replace(c, room=np.full_like(c.room, 90)), charges) == ["too little is traded in the stock"]


def test_unknown_costs_mean_no_trade(charges: Charges):
    t = tables({})
    assert refused(t, signal(), costs(t, enter=NAN, leave=NAN), charges) == ["the cost is not known"]


# --- the account -----------------------------------------------------------------------------------------------------

ACCOUNT = Limits(
    capital=100_000, per_stock=20_000, per_industry=50_000, per_side=100_000, max_positions=10, max_trades=40, daily_loss=1e9
)


def many(n: int, **kw: float) -> Signals:
    return together(*(signal(stock=i, **kw) for i in range(n)))  # type: ignore[arg-type]


@pytest.mark.parametrize("limits, trades, why", [
    (ACCOUNT, 4, "no money left"),  # industries A and B take turns: at most 50,000 each, so two trades of 20,000 in each
    (replace(ACCOUNT, per_industry=100_000), 5, "no money left"),
    (replace(ACCOUNT, per_industry=100_000, per_side=60_000), 3, "no money left"),
    (replace(ACCOUNT, per_industry=100_000, max_positions=2), 2, "enough positions or trades"),
    (replace(ACCOUNT, per_industry=100_000, max_trades=1), 1, "enough positions or trades"),
])  # fmt: skip
def test_limits_of_the_account(charges: Charges, limits: Limits, trades: int, why: str):
    t = tables({}, stocks=8)
    r = run(t, many(8, stop=99.9, chase=0.001), costs(t), charges, limits, FLAT)
    full = [x for x in r.trades if x.value > 15_000]
    assert len(full) == trades and why in r.refused and r.most_used <= limits.capital and r.short_of_money


def test_money_is_kept_for_the_worst_price_an_order_allows(charges: Charges):
    """Two orders may cost up to 1% more than their signal price. What that would take is not given to a third one."""
    t = tables({}, stocks=3)
    r = run(t, many(3), costs(t), charges, replace(ACCOUNT, per_stock=50_000, per_industry=1e5), FLAT)
    assert [x.shares for x in r.trades] == [495, 495] and r.refused == {"no money left": 1}


def test_the_best_rank_is_served_first_and_ties_do_not_follow_the_alphabet(charges: Charges):
    t = tables({}, stocks=8)
    two = replace(ACCOUNT, max_positions=2)
    ranked = together(*(signal(stock=i, rank=i) for i in range(8)))
    assert {x.stock for x in run(t, ranked, costs(t), charges, two, FLAT).trades} == {6, 7}
    chosen = {tuple(sorted(x.stock for x in run(t, many(8), costs(t), charges, two, FLAT, seed=k).trades)) for k in range(12)}
    assert len(chosen) > 5


def test_the_order_of_equal_signals_changes_from_day_to_day(charges: Charges):
    one_day = tables({}, stocks=8)
    wide = {
        k: np.repeat(getattr(one_day, k), 12, axis=1)
        for k in ("open", "high", "low", "close", "volume", "fault", "before", "footing", "member", "tick", "step")
    }
    t = replace(one_day, days=tuple(date(2026, 1, d) for d in range(5, 17)), trading=np.ones((12, SLOTS), bool), **wide)
    s = many(8)
    every = Signals(*(np.tile(getattr(s, k), 12) if k != "day" else np.repeat(np.arange(12), 8) for k in
                      ("stock", "day", "bar", "side", "price", "stop", "target", "leave_after", "hold", "rank")), s.chase)  # fmt: skip
    r = run(t, every, costs(t), charges, replace(ACCOUNT, max_positions=2), FLAT)
    chosen = {tuple(sorted(x.stock for x in r.trades if x.day == d)) for d in range(12)}
    assert len(chosen) > 5


def test_a_stock_is_held_once_and_its_money_returns(charges: Charges):
    t = tables({20: (99, 99, 90, 95)}, stocks=1)
    s = together(signal(bar=10, stop=98), signal(bar=15, stop=98), signal(bar=20, price=95, stop=80))
    r = run(t, s, costs(t), charges, ACCOUNT, FLAT)
    assert [(x.signal, x.entry_bar) for x in r.trades] == [(0, 11), (2, 21)] and r.refused == {"the stock is already held": 1}


def test_the_daily_loss_ends_the_day(charges: Charges):
    """Four positions fall by 5% at 11:00: 4,000 rupees of 80,000. At a limit of 2,000 all are closed at the next price."""
    t = tables({21: (100, 100, 95, 95), 22: (95, 95, 95, 95), 30: (200, 200, 200, 200)}, stocks=4)
    s = together(many(4, stop=50, chase=0.001), signal(bar=25, stock=0, price=95, stop=50))
    r = run(t, s, costs(t), charges, replace(ACCOUNT, per_industry=1e5, daily_loss=2000), FLAT)
    assert {(x.exit_bar, x.exit_price, x.reason) for x in r.trades} == {(22, 95.0, "daily loss")} and len(r.trades) == 4
    assert r.stopped_days == 1 and r.refused == {"trading had stopped for the day": 1}


def test_leaving_after_the_daily_loss_costs_as_much_as_any_hurried_order(charges: Charges):
    t = tables({21: (100, 100, 95, 95), **dict.fromkeys(range(22, SLOTS), (95, 95, 95, 95))}, stocks=1)
    r = run(t, signal(chase=0.001), costs(t, enter=0.002, leave=0.0005), charges, replace(ACCOUNT, daily_loss=500), FLAT)
    assert [(x.exit_bar, x.reason) for x in r.trades] == [(22, "daily loss")]
    assert r.trades[0].exit_price == pytest.approx(95 * (1 - 0.002), abs=0.006)


@pytest.mark.parametrize("less_than_the_loss, stopped", [(1.0, True), (-1.0, False)])
def test_the_daily_loss_counts_what_closing_would_cost(charges: Charges, less_than_the_loss: float, stopped: bool):
    """The price stands still. Selling 198 shares 1% below it, charges included, is a loss already."""
    t = tables({})
    c = costs(t, leave=0.01)
    loss = 198 * 1.0 + charges.on(t.days[0]).total(100_00 * 198, 99_00 * 198) / 100
    r = run(t, signal(chase=0.01), c, charges, replace(ACCOUNT, daily_loss=loss - less_than_the_loss), FLAT)
    assert [(x.shares, x.reason) for x in r.trades] == [(198, "daily loss" if stopped else "square-off")]


def test_the_daily_loss_adds_closed_and_open_trades(charges: Charges):
    """198 shares lose 5 rupees each and are closed at 11:00, then the other position falls by 6. Neither alone reaches 1,700."""
    px = tables({}, stocks=2).open.copy()
    px[0, 0, 21:], px[1, 0, 25:] = 95, 94
    t = replace(tables({}, stocks=2), open=px, high=px, low=px, close=px)
    s = together(signal(stock=0, stop=95.5, chase=0.001), signal(stock=1, chase=0.001))
    r = run(t, s, costs(t), charges, replace(ACCOUNT, per_industry=1e5, daily_loss=1700), FLAT)
    assert [(x.stock, x.exit_bar, x.reason) for x in r.trades] == [(0, 21, "stop"), (1, 26, "daily loss")]
    alone = run(t, signal(stock=1), costs(t), charges, replace(ACCOUNT, per_industry=1e5, daily_loss=1700), FLAT)
    assert [x.reason for x in alone.trades] == ["square-off"]


def test_risk_per_trade_includes_costs(charges: Charges):
    t = tables({11: (100.5, 100.5, 90, 95)})  # filled at the worst price the order allows, then stopped out
    lim = replace(ACCOUNT, per_stock=1e5, per_industry=1e5, risk_per_trade=500)
    x = run(t, signal(stop=99, chase=0.5), costs(t, stop=0.001, enter=0.0), charges, lim, FLAT).trades[0]
    assert -500 <= x.net < -480
    assert "the account needs a stop" in run(t, signal(), costs(t), charges, lim, FLAT).refused


# --- whole markets ---------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def market(calendar: Calendar) -> Tables:
    t = invent(tuple(calendar.full_days(date(2022, 1, 3), date(2022, 9, 30))), stocks=12, seed=21)
    rng = np.random.default_rng(4)
    fault = np.where(rng.random(t.fault.shape) < 0.03, rng.integers(0, SLOTS, t.fault.shape), NO_FAULT)
    v = t.volume.copy()
    v[rng.random(v.shape) < 0.002] = 0
    return replace(t, fault=fault, volume=v)


def random_signals(t: Tables, seed: int, share: float = 0.012) -> Signals:
    rng = np.random.default_rng(seed)
    hit = rng.random(t.open.shape) < share
    hit[:, :20] = False
    stock, day, bar = np.nonzero(hit)
    order = np.lexsort((stock, bar, day))
    stock, day, bar = stock[order], day[order], bar[order]
    n = len(stock)
    side = rng.choice([-1, 1], n)
    price = t.close[stock, day, bar]
    risk = price * rng.uniform(0.002, 0.012, n)
    stop = np.where(rng.random(n) < 0.85, np.round((price - side * risk) / 0.05) * 0.05, np.nan)
    target = np.where(rng.random(n) < 0.7, np.round((price + side * risk * rng.uniform(0.5, 3, n)) / 0.05) * 0.05, np.nan)
    leave = np.where(rng.random(n) < 0.3, np.minimum(bar + rng.integers(1, 40, n), NEVER), NEVER)
    hold = np.where(rng.random(n) < 0.3, rng.integers(1, 40, n), NEVER)
    return Signals(stock, day, bar, side, price, stop, target, leave, hold, np.round(rng.random(n), 1))


def expected(t: Tables, c: Costs, s: Signals, i: int) -> tuple[int, float, int, float, str] | None:
    """One signal traded alone, written the other way round: find the first moment of each possible end, take the earliest."""
    n, d, b, way = int(s.stock[i]), int(s.day[i]), int(s.bar[i]), int(s.side[i])
    o, h, lo, cl, v = (getattr(t, k)[n, d] for k in ("open", "high", "low", "close", "volume"))
    e, fault = b + 1, int(t.fault[n, d])
    alive = (v > 0) & np.isfinite(o)
    if (
        e >= FLAT
        or e > fault
        or not alive[e]
        or not np.isfinite(c.enter[n, d, e])
        or int(min(1e5, c.room[n, d, e]) / (s.price[i] + s.collar()[i])) <= 0
    ):
        return None
    base = t.late.open[n, d, e] if t.late else o[e]
    fill = base * (1 + way * c.enter[n, d, e])
    if abs(base / t.before[n, d] - 1) >= c.band:
        return None
    if way * (fill - s.price[i]) > s.collar()[i] + 1e-9 or way * (s.price[i] - base) > s.collar()[i] + 1e-9:
        return None
    worst, best = (lo.copy(), h.copy()) if way > 0 else (h.copy(), lo.copy())
    if t.late:
        worst[e] = t.late.low[n, d, e] if way > 0 else t.late.high[n, d, e]
    first = np.where(np.arange(SLOTS) == e, base, o)
    watch = alive & (np.arange(SLOTS) >= e) & (np.arange(SLOTS) < fault)
    ends: list[tuple[int, int, float, str]] = []  # bar, order within the bar, price after costs, reason
    dear = {
        k: np.where(np.isfinite(getattr(c, k)[n, d]), getattr(c, k)[n, d], np.nanmax(c.stop[n, d]))
        for k in ("enter", "leave", "stop")
    }
    if fault == e:
        return e, round(fill, 2), e + 1, round(base * (1 - way * np.nanmax(c.stop[n, d, : e + 2])), 2), "price fault"
    if fault < SLOTS:
        ends.append(
            (
                fault,
                -1,
                cl[max(k for k in range(e, fault) if np.isfinite(cl[k]))] * (1 - way * np.nanmax(c.stop[n, d, : fault + 1])),
                "price fault",
            )
        )
    after = np.flatnonzero(alive & (np.arange(SLOTS) > e) & (np.arange(SLOTS) < fault))
    for k in after:
        if k >= FLAT:
            ends.append((k, 0, o[k] * (1 - way * dear["leave"][k]), "square-off"))
        elif k > s.leave_after[i] and np.isfinite(t.late.open[n, d, k] if t.late else 1.0):
            p = t.late.open[n, d, k] if t.late else o[k]
            ends.append((k, 0, p * (1 - way * dear["enter"][k]), "condition"))
        elif k - e >= s.hold[i]:
            ends.append((k, 0, o[k] * (1 - way * dear["leave"][k]), "time"))
    if np.isfinite(s.stop[i]):
        for k in np.flatnonzero(watch & (way * (worst - s.stop[i]) <= 0))[:1]:
            p = way * min(way * first[k], way * s.stop[i])
            cost = max(dear["stop"][k], c.stop_share_to_extreme * abs(p - worst[k]) / p)
            ends.append((k, 1, p * (1 - way * cost), "stop"))
    if np.isfinite(s.target[i]):
        far = max(0.05, 2e-4 * s.target[i])
        real = (c.lone[n, d] & (1 if way > 0 else 2)) == 0
        for k in np.flatnonzero(watch & real & (np.arange(SLOTS) > e) & (way * (best - s.target[i]) >= far - 1e-9))[:1]:
            ends.append((k, 2, s.target[i], "target"))
    if not ends:
        return None if not np.isfinite(cl).any() else (e, round(fill, 2), SLOTS - 1, 0.0, "no more prices")
    k, _, p, why = min(ends)
    return e, round(fill, 2), int(k), round(p, 2), why


@pytest.mark.parametrize("minutes", [True, False])
def test_every_trade_equals_an_independent_calculation(market: Tables, config: Path, charges: Charges, minutes: bool):
    t = market if minutes else replace(market, late=None)
    c = measure(t, load_fills(config / "fills.yaml"), 1e5)
    s = random_signals(t, 1, 0.03)
    r = run(t, s, c, charges, Limits.alone(1e5), FLAT)
    got = {x.signal: (x.entry_bar, x.entry_price, x.exit_bar, x.exit_price, x.reason) for x in r.trades}
    seen: dict[str, int] = defaultdict(int)
    for i in range(len(s)):
        want = expected(t, c, s, i)
        assert (i in got) == (want is not None), (i, want, got.get(i))
        if want is not None:
            assert got[i][:3] == (want[0], pytest.approx(want[1], abs=0.0101), want[2]) and got[i][4] == want[4]
            assert want[4] == "no more prices" or got[i][3] == pytest.approx(want[3], abs=0.0101)
            seen[want[4]] += 1
    assert len(got) > 3000 and set(seen) >= {"stop", "target", "condition", "time", "square-off", "price fault"}


def test_the_account_keeps_its_limits_on_every_bar(market: Tables, config: Path, charges: Charges):
    """Recalculated from the list of trades alone."""
    c = measure(market, load_fills(config / "fills.yaml"), 5e4)
    lim = Limits(5e5, 5e4, 1.2e5, 3e5, 8, 12, 1500)
    s = random_signals(market, 2, 0.05)
    r = run(market, s, c, charges, lim, FLAT)
    assert len(r.trades) > 1000 and r.stopped_days > 3
    by_day: dict[int, list[Trade]] = defaultdict(list)
    for x in r.trades:
        by_day[x.day].append(x)
    for trades in by_day.values():
        assert len(trades) <= lim.max_trades
        for b in range(SLOTS):
            held = [x for x in trades if x.entry_bar <= b < x.exit_bar]
            assert len({x.stock for x in held}) == len(held) <= lim.max_positions
            assert sum(x.value for x in held) <= lim.capital and all(x.value <= lim.per_stock * 1.0001 for x in held)
            for k in set(market.industry):
                assert sum(x.value for x in held if market.industry[x.stock] == k) <= lim.per_industry
            for way in (1, -1):
                assert sum(x.value for x in held if x.side == way) <= lim.per_side
    counted = sum(r.refused.values()) + len(r.trades)
    assert counted == len(s)  # every signal is accounted for


def test_the_future_never_changes_the_past(market: Tables, config: Path, charges: Charges):
    """From bar 40 of day 150 on, all prices are replaced. What happened before stays the same to the paisa."""
    other = invent(market.days, stocks=12, seed=77)
    cols = {}
    for k in ("open", "high", "low", "close", "volume"):
        x = getattr(market, k).copy()
        x[:, 150, 40:], x[:, 151:] = getattr(other, k)[:, 150, 40:], getattr(other, k)[:, 151:]
        cols[k] = x
    fs, lim = load_fills(config / "fills.yaml"), Limits(5e5, 5e4, 2e5, 5e5, 10, 40, 10_000)
    s = random_signals(market, 3, 0.03)
    before = s.take(np.flatnonzero((s.day < 150) | ((s.day == 150) & (s.bar < 40))))
    results = []
    for t in (replace(market, late=None), replace(market, late=None, **cols)):
        r = run(t, before, measure(t, fs, 5e4), charges, lim, FLAT)
        results.append([x for x in r.trades if x.day < 150 or x.exit_bar < 40])
    assert results[0] == results[1] and len(results[0]) > 1000


@pytest.mark.parametrize("minutes", [True, False])
def test_a_running_day_is_decided_like_a_finished_one(market: Tables, config: Path, charges: Charges, minutes: bool):
    """Live, the next bar does not exist yet when an order is written. Orders and refusals must be the same as in the finished day."""
    t = market if minutes else replace(market, late=None)
    fs, lim, d = load_fills(config / "fills.yaml"), Limits(5e5, 5e4, 2e5, 5e5, 10, 40, 10_000), 150
    s = random_signals(t, 8, 0.3)
    s = s.take(np.flatnonzero(s.day == d))

    def orders(x: Tables, signals: Signals) -> list[tuple[object, ...]]:
        log: list[tuple[object, ...]] = []
        run(x, signals, measure(x, fs, 5e4), charges, lim, FLAT, log=lambda *a: log.append(a))
        return [a[1:] for a in log if a[2] in ("order", "refused")]  # without the day

    whole, seen = orders(t, s), 0
    for b in (19, 25, 33, 47, 60, 67):
        cols = {}
        for k in ("open", "high", "low", "close", "volume"):
            x = getattr(t, k)[:, : d + 1].copy()
            x[:, d, b + 1 :] = NAN
            cols[k] = x
        late = None
        if t.late:
            parts = [getattr(t.late, k)[:, : d + 1].copy() for k in ("open", "high", "low")]
            for x in parts:
                x[:, d, b + 1 :] = NAN
            late = Late(*parts)
        cut = replace(t.span(0, d + 1), **cols, late=late)
        now = [a for a in orders(cut, s.take(np.flatnonzero(s.bar <= b))) if a[0] == b]
        assert now == [a for a in whole if a[0] == b]
        seen += len(now)
    assert seen > 10


def test_order_and_names_of_other_stocks_do_not_matter(market: Tables, config: Path, charges: Charges):
    s = random_signals(market, 5, 0.03)
    fs, lim = load_fills(config / "fills.yaml"), Limits(5e5, 5e4, 2e5, 5e5, 10, 40, 10_000)
    a = run(market, s, measure(market, fs, 5e4), charges, lim, FLAT)
    turned = market.only(tuple(reversed(market.symbols)))
    back = s.stock * -1 + len(market.symbols) - 1
    order = np.lexsort((back, s.bar, s.day))
    b = run(turned, _reordered(s, back, order), measure(turned, fs, 5e4), charges, lim, FLAT)
    np.testing.assert_allclose(a.net(), b.net(), atol=1e-6)


def _reordered(s: Signals, stock: np.ndarray, order: np.ndarray) -> Signals:
    names = ("day", "bar", "side", "price", "stop", "target", "leave_after", "hold", "rank")
    return Signals(stock[order], *(getattr(s, k)[order] for k in names), s.chase)
