from __future__ import annotations

import shutil
from dataclasses import replace
from datetime import date
from decimal import Decimal
from pathlib import Path

import numpy as np
import pytest

from truthchecker.core.errors import ConfigError
from truthchecker.core.sessions import SLOTS, Calendar
from truthchecker.data.dataset import Datasets
from truthchecker.data.markets import invent
from truthchecker.data.tables import Tables
from truthchecker.trading.charges import ITEMS, Charges, load_charges
from truthchecker.trading.fills import Costs, FillSettings, load_fills, measure, trailing_mean

DAY = date(2026, 12, 24)

# Worked out separately with exact fractions and rates typed from the official pages
BY_HAND = [
    ("long", "150.35", "150.80", 1, "zerodha", "0.16"), ("short", "99.95", "99.90", 1, "zerodha", "0.10"),
    ("long", "1480.50", "1495.25", 22, "zerodha", "34.83"), ("short", "1495.25", "1480.50", 22, "zerodha", "34.83"),
    ("long", "1010.10", "1010.05", 66, "zerodha", "70.85"), ("long", "1010", "1011", 66, "zerodha", "70.86"),
    ("short", "995.03", "995.04", 67, "zerodha", "70.85"), ("long", "812.40", "806.15", 5000, "zerodha", "1479.47"),
    ("short", "3456.70", "3401.05", 3000, "zerodha", "3715.38"), ("long", "12345", "12401", 10000, "zerodha", "44009.69"),
    ("long", "1000", "1010", 50, "zerodha", "53.47"), ("long", "1010", "1000", 50, "zerodha", "53.36"),
    ("long", "100", "101", 10, "angelone", "12.15"), ("short", "500", "500", 10, "angelone", "13.58"),
    ("long", "1480.50", "1495.25", 22, "upstox", "58.85"), ("long", "1000", "1000", 20, "kotakneo", "30.70"),
    ("short", "1495.25", "1480.50", 22, "kotakneo", "35.25"),
]  # fmt: skip


def legs(side: str, entry: str, exit_: str, qty: int) -> tuple[int, int]:
    a, b = (int(Decimal(x) * 100) * qty for x in (entry, exit_))
    return (a, b) if side == "long" else (b, a)


@pytest.mark.parametrize("side, entry, exit_, qty, plan, total", BY_HAND)
def test_round_trips_equal_the_hand_calculation(config: Path, side: str, entry: str, exit_: str, qty: int, plan: str, total: str):
    assert load_charges(config, plan).on(DAY).total(*legs(side, entry, exit_, qty)) == int(Decimal(total) * 100)


def test_charges_equal_exact_decimals(config: Path):
    """Against a second way of calculating, on every rate period and plan."""
    rng = np.random.default_rng(1)
    c = {p: load_charges(config, p) for p in ("zerodha", "angelone", "kotakneo")}
    days = [date(2022, 6, 1), date(2022, 8, 1), date(2023, 6, 1), date(2024, 6, 3), date(2025, 6, 2), DAY]
    txn = ["0.000034501", "0.000034501", "0.0000335", "0.0000332", "0.0000307", "0.0000307"]
    plans = {"zerodha": (20, "0.0003", 0), "angelone": (20, "0.001", 5), "kotakneo": (10, "0.0005", 0)}
    for _ in range(3000):
        k, name = int(rng.integers(len(days))), str(rng.choice(list(plans)))
        bought, sold = (int(x) for x in 10 ** rng.uniform(3, 10, 2))
        flat, pct, least = plans[name]
        b, s = Decimal(bought) / 100, Decimal(sold) / 100
        fee = sum(max(min(Decimal(flat), Decimal(pct) * v), Decimal(least)) for v in (b, s))
        exchange, sebi = Decimal(txn[k]) * (b + s), Decimal("0.000001") * (b + s)
        gst = Decimal("0.18") * (fee + exchange + (sebi if k else 0))
        items = [fee, Decimal("0.00025") * s, exchange, sebi, Decimal("0.00003") * b, gst]
        expected = tuple(int((x * 100).quantize(Decimal(1), rounding="ROUND_HALF_UP")) for x in items)
        assert c[name].on(days[k]).items(bought, sold) == expected


@pytest.mark.parametrize(
    "day, total", [(date(2022, 8, 1), 3538), (date(2023, 6, 1), 3529), (date(2024, 6, 3), 3527), (DAY, 3508)]
)
def test_old_trades_pay_the_rates_of_their_day(config: Path, day: date, total: int):
    assert load_charges(config, "zerodha").on(day).total(3_300_000, 3_300_000) == pytest.approx(total, abs=1)


def test_tax_falls_on_the_sale_and_stamp_duty_on_the_purchase(config: Path):
    items = dict(zip(ITEMS, load_charges(config, "zerodha").on(DAY).items(1_000_000, 0), strict=True))
    assert items["stt"] == 0 and items["stamp"] == 30
    items = dict(zip(ITEMS, load_charges(config, "zerodha").on(DAY).items(0, 1_000_000), strict=True))
    assert items["stt"] == 250 and items["stamp"] == 0


def test_what_blocks_a_positive_verdict(config: Path):
    first, last, today = date(2022, 1, 3), date(2025, 12, 31), date(2026, 12, 27)
    c = load_charges(config)
    assert c.broker == "unknown" and any("your broker is not known" in x for x in c.open_points(last, today))
    z = load_charges(config, "zerodha")
    assert z.open_points(last, today) == []
    assert z.second_hand(first, last) == ["sebi", "gst", "gst_on_sebi_fee"]
    late = z.open_points(last, date(2027, 4, 1))
    assert any("stt_sell" in x for x in late) and len(z.open_points(last, date(2028, 1, 1))) == 7  # six rates and the plan


def test_a_later_or_only_confirmed_rate_leaves_old_results_alone(config: Path):
    """The numbers of a test do not change when a rate is added for next year. If it is higher, the old result is too good."""
    z, last = load_charges(config, "zerodha"), date(2025, 12, 31)
    stt = z.rates["stt_sell"]

    def add(start: date, value: str) -> Charges:
        new = replace(stt[-1], start=start, value=value, check_by=date(2029, 1, 1))
        return replace(z, rates={**z.rates, "stt_sell": tuple(sorted((*stt, new), key=lambda e: e.start))}, _cache={})

    assert add(date(2024, 5, 1), "0.000250").numbers(last) == z.numbers(last) == add(date(2027, 4, 1), "0.0005").numbers(last)
    assert add(date(2024, 5, 1), "0.0005").numbers(last) != z.numbers(last)
    [up] = add(date(2027, 1, 1), "0.0005").open_points(last, date(2027, 1, 4))
    assert "from Rs 53 to Rs 66 on Rs 50,000" in up
    assert add(date(2027, 1, 1), "0.0001").open_points(last, date(2027, 1, 4)) == []
    # The rate of today must have been looked at, not the one of the last tested day.
    late = {x for x in add(date(2027, 1, 1), "0.0001").open_points(last, date(2027, 5, 3)) if "checked again" in x}
    assert late and not any("stt_sell" in x for x in late) and any("stt_sell" in x for x in z.open_points(last, date(2027, 5, 3)))


@pytest.mark.parametrize("old, new, tells", [
    ("      status: VERIFIED", "      status: TODO", "is not one of"),
    ("      status: VERIFIED", "      status: Verified", "is not one of"),
    ('value: "0.18"', 'value: "18%"', "not a number"), ('value: "0.18"', 'value: "-0.18"', "negative"),
    ("  sebi:", "  sebbi:", "exactly"), ("      check_by: 2027-03-31\n", "", "'check_by' is missing"),
])  # fmt: skip
def test_a_careless_rate_file_is_refused(config: Path, tmp_path: Path, old: str, new: str, tells: str):
    for f in ("charges.yaml", "brokerage.yaml"):
        shutil.copy(config / f, tmp_path)
    p = tmp_path / "charges.yaml"
    assert old in p.read_text()
    p.write_text(p.read_text().replace(old, new, 1))
    with pytest.raises(ConfigError, match=tells):
        load_charges(tmp_path)


def test_no_rate_no_trade(config: Path):
    with pytest.raises(ConfigError, match="no stt_sell rate"):
        load_charges(config).on(date(2021, 12, 31))
    with pytest.raises(ConfigError, match="unknown broker"):
        load_charges(config, "somebody")


# --- fills -----------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def market(calendar: Calendar) -> Tables:
    return invent(tuple(calendar.full_days(date(2022, 1, 3), date(2022, 7, 29))), stocks=5, seed=11)


@pytest.fixture(scope="module")
def settings(config: Path) -> FillSettings:
    return load_fills(config / "fills.yaml")


@pytest.mark.parametrize("side", [1, -1])
@pytest.mark.parametrize("broker", ["zerodha", "angelone"])
def test_break_even_is_the_first_paisa_without_a_loss(config: Path, side: int, broker: str):
    day = load_charges(config, broker).on(DAY)
    for price, shares in ((100_000, 50), (100_000, 1), (2_500, 2_000), (315_055, 15), (150, 3)):

        def net(move: int, price: int = price, shares: int = shares) -> int:
            a, z = price * shares, (price + side * move) * shares
            return (z - a) * side - day.total(*((a, z) if side > 0 else (z, a)))

        move = day.break_even(price, shares, side)
        if move is None:
            assert net(price if side < 0 else 10 * price) < 0
        else:
            assert net(move) >= 0 and (move == 0 or net(move - 1) < 0)


def test_trailing_mean_against_a_plain_loop():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(3, 90, 2))
    x[rng.random(x.shape) < 0.3] = np.nan
    got = trailing_mean(x, 20, 8)
    for i, d, k in np.ndindex(x.shape):
        w = x[i, max(0, d - 20) : d, k]
        w = w[np.isfinite(w)]
        assert np.isnan(got[i, d, k]) if len(w) < 8 else got[i, d, k] == pytest.approx(w.mean())


def test_costs_by_hand_at_one_place(market: Tables, settings: FillSettings):
    """The formula written out for one stock, day and bar."""
    c = measure(market, settings, 50_000)
    i, d, s = 2, 100, 30  # 11:45
    days = range(d - 60, d)
    jump = np.mean([np.mean([abs(market.open[i, j, k] / market.close[i, j, k - 1] - 1) for k in range(1, 69)]) for j in days])
    group = range(24, 45)
    width = market.high / market.low - 1
    usual = np.mean([np.median(width[i, j, 24:45]) for j in days])
    wild = 0.8 + 0.2 * min(width[i, d, s - 1] / usual, 8)
    half = max(jump * 0.92 * wild, 0.5 * 0.05 / market.open[i, d, s])
    move = market.close / market.open - 1
    day_move = np.sqrt(np.mean([np.sum(move[i, j] ** 2) for j in days]))
    rupees = np.mean([np.sum(market.close[i, j] * market.volume[i, j]) for j in days])
    impact = day_move * np.sqrt(50_000 / rupees)
    assert c.leave[i, d, s] == pytest.approx(1.5 * half + impact)
    assert c.stop[i, d, s] == pytest.approx(4 * half + impact)
    assert c.enter[i, d, s] == pytest.approx(c.leave[i, d, s])  # the price a minute later is known, so no allowance
    late = np.sqrt(np.mean([np.mean([move[i, j, k] ** 2 for k in group]) for j in days])) * 0.5 * np.sqrt(60 / 300)
    from dataclasses import replace

    without = measure(replace(market, late=None), settings, 50_000)
    assert without.enter[i, d, s] == pytest.approx(1.5 * half + impact + late)
    assert c.measured_delay and not without.measured_delay
    traded = market.close[i, d, s - 1] * market.volume[i, d, s - 1]
    typical = np.mean([np.median(market.close[i, j, 24:45] * market.volume[i, j, 24:45]) for j in days])
    assert c.room[i, d, s] == pytest.approx(0.01 * min(traded, typical))


def test_half_a_day_is_not_a_quiet_day(market: Tables, settings: FillSettings):
    """Prices fail at noon on ten days. Those days must not make the share look less traded, or its orders dearer."""
    fault = market.fault.copy()
    fault[2, 80:90] = 33
    whole, broken = (measure(t, settings, 50_000) for t in (market, replace(market, fault=fault)))
    assert broken.leave[2, 100, 30] == pytest.approx(whole.leave[2, 100, 30], rel=0.05)
    least = np.nansum(market.close[2, 80:90, :33] * market.volume[2, 80:90, :33]) / np.nansum(
        market.close[2, 80:90] * market.volume[2, 80:90]
    )
    assert least < 0.6
    days = [j for j in range(40, 100) if not 80 <= j < 90]
    rupees = np.mean([np.sum(market.close[2, j] * market.volume[2, j]) for j in days])
    move = np.sqrt(np.mean([np.sum((market.close[2, j] / market.open[2, j] - 1) ** 2) for j in days]))
    assert broken.leave[2, 100, 30] - 1.5 * _half(broken) == pytest.approx(move * np.sqrt(50_000 / rupees), rel=1e-6)


def test_prices_after_a_fault_say_nothing_about_the_spread(market: Tables, settings: FillSettings):
    """From noon on the prices of ten days jump wildly. The program knows that they are wrong and must not take them for a wide spread."""
    fault, open_ = market.fault.copy(), market.open.copy()
    fault[2, 80:90] = 33
    open_[2, 80:90, 33:] *= 1.05
    wild = measure(replace(market, fault=fault, open=open_), settings, 50_000)
    calm = measure(replace(market, fault=fault), settings, 50_000)
    assert wild.leave[2, 100, 30] == pytest.approx(calm.leave[2, 100, 30]) and wild.stop[2, 100, 30] == pytest.approx(
        calm.stop[2, 100, 30]
    )


def test_while_the_broker_is_unknown_the_cheapest_plan_counts(config: Path):
    c = load_charges(config)
    trip = {k: c.of(k).on(DAY).total(5_000_000, 5_000_000) for k in c.plans}
    assert c.broker == "unknown" and c.on(DAY).total(5_000_000, 5_000_000) == min(trip.values()) < max(trip.values())


def _half(c: Costs) -> float:
    """Half the spread at (2, 100, 30), from the difference between a stop and a market order."""
    return float(c.stop[2, 100, 30] - c.leave[2, 100, 30]) / 2.5


def test_the_first_bar_does_not_count_as_usual(market: Tables, settings: FillSettings):
    """It moves and trades more than any other, and no order fills in it. Three times its range or volume changes nothing later."""
    high, volume = market.high.copy(), market.volume.copy()
    high[:, :, 0] += 3 * (high[:, :, 0] - market.low[:, :, 0])
    volume[:, :, 0] *= 3
    a = measure(market, settings, 50_000)
    wide, busy = measure(replace(market, high=high), settings, 50_000), measure(replace(market, volume=volume), settings, 50_000)
    for k in ("enter", "leave", "stop", "room"):
        np.testing.assert_array_equal(getattr(a, k)[:, :, 2:], getattr(wide, k)[:, :, 2:], err_msg=k)
    np.testing.assert_array_equal(a.room[:, :, 2:], busy.room[:, :, 2:])
    assert np.isfinite(a.room[:, 30:, 2]).any()


def test_a_wild_bar_makes_the_next_order_dearer_up_to_a_limit(market: Tables, settings: FillSettings):
    def half_after(times: float) -> float:
        """Half-spread in the bar after one whose range was `times` the usual one."""
        i, d, b = 0, 40, 30
        high, low = market.high.copy(), market.low
        usual = float(np.nanmedian(market.high[i, 20:40, 24:63] / market.low[i, 20:40, 24:63] - 1))
        high[i, d, b] = low[i, d, b] * (1 + times * usual)
        opens = market.open.copy()
        opens[:, :, 1:] = market.close[:, :, :-1] * 1.0005  # a spread that is much wider than the price step
        return float(measure(replace(market, open=opens, high=high), settings, 50_000, favourable=True).enter[i, d, b + 1])

    quiet, lively, wild, wilder = (half_after(k) for k in (1, 4, 20, 100))
    assert quiet < lively < wild == wilder
    assert wild / quiet == pytest.approx(settings.wild_constant + settings.wild_slope * settings.wild_cap, rel=0.1)


def test_costs_never_know_the_future(market: Tables, settings: FillSettings):
    """Everything from bar 40 of day 90 on is replaced by other prices. Costs up to that bar stay the same."""
    other = invent(market.days, stocks=5, seed=99)
    cols = {}
    for k in ("open", "high", "low", "close", "volume"):
        x = getattr(market, k).copy()
        x[:, 90, 40:], x[:, 91:] = getattr(other, k)[:, 90, 40:], getattr(other, k)[:, 91:]
        cols[k] = x
    from dataclasses import replace

    a, b = measure(market, settings, 5e4), measure(replace(market, **cols), settings, 5e4)
    for k in ("enter", "leave", "stop", "room"):
        x, y = getattr(a, k), getattr(b, k)
        np.testing.assert_array_equal(x[:, :90], y[:, :90])
        np.testing.assert_array_equal(x[:, 90, :40], y[:, 90, :40])  # bar 40 itself looks at bar 39 and its own open
        assert (x[:, 91:] != y[:, 91:]).any()


def test_a_known_spread_is_found(calendar: Calendar, settings: FillSettings):
    """Trades that alternate at random between bid and ask, 4 hundredths of a percent apart."""
    rng = np.random.default_rng(3)
    days = tuple(calendar.full_days(date(2022, 1, 3), date(2022, 4, 29)))
    d, half = len(days), 2e-4
    mid = np.exp(np.cumsum(rng.normal(0, 1e-5, (1, d, SLOTS, 100)), axis=3) + 7)
    trade = mid * (1 + half * rng.choice([-1.0, 1.0], mid.shape))
    base = invent(days, 1, seed=1, minute_history=False)
    from dataclasses import replace

    trade[:, :, 1:, 0] = mid[:, :, :-1, -1] * (1 + half * rng.choice([-1.0, 1.0], mid[:, :, 1:, 0].shape))
    t = replace(base, open=trade[..., 0], close=trade[..., -1], high=trade.max(3), low=trade.min(3), tick=np.full((1, d), 0.01))
    assert np.nanmedian(measure(t, settings, 5e4).half_spread) == pytest.approx(half, rel=0.05)


def test_no_measurement_no_trade(market: Tables, settings: FillSettings):
    c = measure(market, settings, 5e4)
    assert np.isnan(c.enter[:, :20]).all() and np.isfinite(c.enter[:, 21:, 1:]).all()


def test_twice_as_expensive_and_as_cheap_as_possible(market: Tables, settings: FillSettings):
    c, low = measure(market, settings, 5e4), measure(market, settings, 5e4, favourable=True)
    twice = c.times(2)
    np.testing.assert_allclose(twice.enter, 2 * c.enter)
    assert twice.stop_share_to_extreme == 0.2 and low.stop_share_to_extreme == 0 == low.target_through
    ok = np.isfinite(c.enter)
    assert (low.enter[ok] < c.enter[ok]).all() and (low.stop[ok] < c.stop[ok]).all()


REAL = Path("datasets")
MEASURED = {  # half-spreads measured by a separate program
    "TCS": (0.76, 0.63, 0.64, 0.63), "NTPC": (1.82, 1.55, 1.23, 1.21), "TATASTEEL": (1.87, 2.20, 1.46, 0.96),
    "ITC": (1.35, 1.12, 1.07, 0.94), "SBIN": (1.14, 1.01, 1.00, 0.76), "MARUTI": (0.90, 0.64, 0.80, 0.93),
}  # fmt: skip


@pytest.mark.skipif(not REAL.exists(), reason="needs the price files")
def test_real_spreads_equal_those_measured_separately(settings: FillSettings):
    """Two programs, the same files."""
    sets = Datasets(REAL)
    t = sets.load(str(sets.all()[0]["id"])).tables
    jump = np.abs(t.open[:, :, 1:69] / t.close[:, :, 0:68] - 1) * 1e4
    year = np.array([d.year for d in t.days])
    for sym, values in MEASURED.items():
        for y, v in zip(range(2022, 2026), values, strict=True):
            assert np.nanmean(jump[t.stock(sym)][year == y]) == pytest.approx(v, rel=0.05), (sym, y)
