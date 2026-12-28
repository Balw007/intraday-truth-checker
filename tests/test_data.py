from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pytest

from truthchecker.core.actions import Action, Actions, Provider, load_actions
from truthchecker.core.errors import DataError, HoldoutLocked
from truthchecker.core.sessions import SLOTS, Calendar, load_calendar
from truthchecker.core.ticks import load_ticks
from truthchecker.core.universe import Universe
from truthchecker.data import checks
from truthchecker.data.dataset import Datasets, load_plan
from truthchecker.data.history import History, Pieces, same
from truthchecker.data.markets import Planted, as_raw, invent
from truthchecker.data.raw import Raw, joined, read_raw, write_raw
from truthchecker.data.tables import NO_FAULT, Tables, build_tables, five_from_one

FIRST, LAST = date(2022, 1, 3), date(2022, 3, 31)


def rebuilt(t: Tables, calendar: Calendar, config: Path, change: Callable[[str, Raw], Raw] | None = None,
            actions: Actions | None = None, live: bool = False, last: date | None = None) -> Tables:  # fmt: skip
    raws = {s: as_raw(t, s) for s in t.symbols}
    if change:
        raws = {s: change(s, r) for s, r in raws.items()}
    return build_tables(raws, calendar, Universe.always(t.symbols, "x"), actions or Actions.none(list(t.symbols)),
                        load_ticks(config / "ticks.yaml"), t.days[0], last or t.days[-1], live=live)  # fmt: skip


def edit(raw: Raw, at: np.ndarray, **values: object) -> Raw:
    cols = {k: getattr(raw, k).copy() for k in ("open", "high", "low", "close", "volume")}
    for k, v in values.items():
        cols[k][at] = v(cols[k][at]) if callable(v) else v
    return replace(raw, **cols)


def bar(raw: Raw, day: date, slot: int) -> np.ndarray:
    return (raw.day == day.toordinal()) & (raw.minute == 555 + 5 * slot)


# --- raw files -------------------------------------------------------------------------------------------------------


def test_raw_file_keeps_every_number(tmp_path: Path, small: Tables):
    raw = as_raw(small, "FAKE0")
    write_raw(tmp_path / "a.parquet", raw)
    assert same(read_raw(tmp_path / "a.parquet", "FAKE0", 5), raw)
    assert raw.minute.min() == 555 and raw.minute.max() == 925


@pytest.mark.parametrize("damage", ["cut", "text", "column", "zone", "empty"])
def test_a_wrong_file_is_named_and_stays(tmp_path: Path, small: Tables, damage: str):
    import pyarrow as pa
    import pyarrow.parquet as pq

    p = tmp_path / "a.parquet"
    write_raw(p, as_raw(small, "FAKE0"))
    if damage == "cut":
        p.write_bytes(p.read_bytes()[:5000])
    elif damage == "text":
        p.write_text("not a price file")
    elif damage == "empty":
        p.write_bytes(b"")
    else:
        table = pq.read_table(p)
        table = (
            table.drop(["high"])
            if damage == "column"
            else table.set_column(5, "time", table.column("time").cast(pa.timestamp("us")))
        )
        pq.write_table(table, p)
    with pytest.raises(DataError):
        read_raw(p, "FAKE0", 5)
    assert p.exists()


# --- tables and faults -----------------------------------------------------------------------------------------------


def test_tables_hold_the_bars_in_their_places(small: Tables, calendar: Calendar, config: Path):
    t = rebuilt(small, calendar, config)
    for k in ("open", "high", "low", "close", "volume", "fault"):
        np.testing.assert_array_equal(getattr(t, k), getattr(small, k))
    np.testing.assert_allclose(t.before[:, 1:], small.before[:, 1:])
    assert np.isnan(t.before[:, 0]).all() and (t.tick == 0.05).all()
    with pytest.raises(ValueError):
        t.close[0, 0, 0] = 1.0


FAULTS: dict[str, Callable[[Raw, date], Raw]] = {
    "missing bar": lambda r, d: r.take(~bar(r, d, 20)),
    "no volume": lambda r, d: edit(r, bar(r, d, 20), volume=0.0),
    "high below close": lambda r, d: edit(r, bar(r, d, 20), high=lambda x: x * 0.99),
    "open outside": lambda r, d: edit(r, bar(r, d, 20), open=lambda x: x * 0.9),
    "price three times too high": lambda r, d: edit(r, bar(r, d, 20), open=lambda x: x * 3, high=lambda x: x * 3,
                                                    low=lambda x: x * 3, close=lambda x: x * 3),
    "high three times too high": lambda r, d: edit(r, bar(r, d, 20), high=lambda x: x * 3),
    "low a third": lambda r, d: edit(r, bar(r, d, 20), low=lambda x: np.round(x / 3 / 0.05) * 0.05),
}  # fmt: skip


@pytest.mark.parametrize("kind", FAULTS)
def test_a_fault_ends_the_day_where_it_shows(small: Tables, calendar: Calendar, config: Path, kind: str):
    day = small.days[10]
    t = rebuilt(small, calendar, config, lambda s, r: FAULTS[kind](r, day) if s == "FAKE2" else r)
    expected = np.full_like(t.fault, NO_FAULT)
    expected[2, 10] = 20
    np.testing.assert_array_equal(t.fault, expected)


def test_frozen_prices_are_noticed_at_the_third_bar(small: Tables, calendar: Calendar, config: Path):
    day = small.days[10]

    def freeze(s: str, r: Raw) -> Raw:
        first = np.flatnonzero(bar(r, day, 30))[0]
        return edit(
            r, np.arange(first + 1, first + 4), **{k: getattr(r, k)[first] for k in ("open", "high", "low", "close", "volume")}
        )

    t = rebuilt(small, calendar, config, freeze)
    assert (t.fault[:, 10] == 32).all()


def test_later_bars_never_change_an_earlier_judgement(small: Tables, calendar: Calendar, config: Path):
    """Scrambling everything after 11:55 leaves the fault, if it came before, where it was."""
    day = small.days[10]
    rng = np.random.default_rng(1)

    def scramble(s: str, r: Raw) -> Raw:
        late = (r.day == day.toordinal()) & (r.minute >= 555 + 5 * 32)
        r = r.take(~bar(r, day, 25))
        late = late[~bar(as_raw(small, s), day, 25)]
        return edit(r, late, close=lambda x: x * rng.uniform(0.5, 2, len(x)))

    assert (rebuilt(small, calendar, config, scramble).fault[:, 10] == 25).all()


def test_a_running_day_is_not_faulty_because_it_is_not_over(small: Tables, calendar: Calendar, config: Path):
    day = small.days[-1]

    def so_far(s: str, r: Raw) -> Raw:
        return r.take((r.day < day.toordinal()) | (r.minute < 555 + 5 * 12))

    live = rebuilt(small, calendar, config, so_far, live=True)
    assert (live.fault == NO_FAULT).all()
    assert (rebuilt(small, calendar, config, so_far).fault[:, -1] == 12).all()


def test_the_day_before_must_really_be_the_day_before(small: Tables, calendar: Calendar, config: Path):
    gone = small.days[20]
    t = rebuilt(small, calendar, config, lambda s, r: r.take(r.day != gone.toordinal()) if s == "FAKE1" else r)
    assert np.isnan(t.before[1, 21]) and np.isfinite(t.before[0, 21]) and t.fault[1, 20] == 0


def test_membership_follows_the_dates_of_the_index(small: Tables, calendar: Calendar, config: Path):
    a, b = small.symbols[:2]
    u = Universe.always(small.symbols, "x")
    joins, leaves = small.days[20], small.days[39]
    u = replace(u, stocks={**u.stocks, a: replace(u.stocks[a], start=joins), b: replace(u.stocks[b], end=leaves)})
    raws = {s: as_raw(small, s) for s in small.symbols}
    t = build_tables(
        raws, calendar, u, Actions.none(list(small.symbols)), load_ticks(config / "ticks.yaml"), small.days[0], small.days[-1]
    )
    assert np.flatnonzero(t.member[0]).tolist() == list(range(20, 60)) and np.flatnonzero(t.member[1]).tolist() == list(range(40))
    assert t.member[2:].all() and np.isfinite(t.close[0, 0]).all()  # the prices before are there, for the measurements


def test_an_evening_session_gives_the_last_price(calendar: Calendar, config: Path):
    """24 October 2022 had only an evening hour. The next day's gap counts from its last price."""
    days = tuple(calendar.full_days(date(2022, 10, 17), date(2022, 10, 28)))
    t = invent(days, stocks=5, seed=2)

    def with_evening(s: str, r: Raw) -> Raw:
        o = date(2022, 10, 24).toordinal()
        first = np.flatnonzero(r.day > o)[0]
        a, b = r.take(np.arange(len(r)) < first), r.take(np.arange(len(r)) >= first)
        start = (o - date(1970, 1, 1).toordinal()) * 1440 + np.arange(1095, 1155, 5)
        p = np.full(12, 777.0)
        return joined(joined(a, Raw(s, 5, start, p, p, p, p, p * 10)), b)

    r = rebuilt(t, calendar, config, with_evening)
    assert (r.before[:, days.index(date(2022, 10, 25))] == 777.0).all() and len(r.days) == len(days)


# --- one-minute bars -------------------------------------------------------------------------------------------------


def test_five_minute_bars_from_one_minute_bars():
    start = np.array([m for m in range(555, 575) if m != 561]) + 1440 * 19000
    p = np.arange(len(start), dtype=float) + 100
    five, late = five_from_one(Raw("A", 1, start, p, p + 0.5, p - 0.5, p + 0.2, np.ones(len(start))))
    assert five.minute.tolist() == [555, 560, 565, 570] and five.volume.tolist() == [5, 4, 5, 5]
    assert five.open.tolist() == [100, 105, 109, 114] and five.close.tolist() == [104.2, 108.2, 113.2, 118.2]
    assert late["open"].tolist() == [101, 106, 110, 115]  # 09:21 is missing, so the next minute counts
    assert late["high"].tolist() == [104.5, 108.5, 113.5, 118.5] and late["low"].tolist() == [100.5, 105.5, 109.5, 114.5]


# --- checks that keep a stock out ------------------------------------------------------------------------------------


def test_a_bar_needs_three_of_its_five_minutes():
    start = (date(2026, 1, 5).toordinal() - 719163) * 1440 + 555
    at = start + np.array([0, 1, 2, 3, 4, 5, 6, 10, 12, 14])
    x = np.arange(100.0, 110.0)
    bars, late = five_from_one(Raw("X", 1, at, x, x, x, x, np.ones(10)))
    assert (bars.start - start).tolist() == [0, 10] and len(late["open"]) == 2


def test_the_price_step_of_old_data_is_known_the_day_before(long: Tables, calendar: Calendar, config: Path):
    """One odd price today changes the judgement of tomorrow, not that of today or of earlier days."""
    a = rebuilt(long, calendar, config)
    day = long.days[70]
    b = rebuilt(long, calendar, config, lambda s, r: edit(r, bar(r, day, 74), close=lambda x: x + 0.02, high=lambda x: x + 0.02))
    assert np.isnan(a.step[:, 0]).all() and np.nanmin(a.step) >= 0.05
    np.testing.assert_array_equal(a.step[:, :71], b.step[:, :71])
    assert (b.step[:, 71:] == 0.01).all()
    assert checks.coarse_days(a, 0)[0] and not checks.coarse_days(a, 0)[25:].any()


def _event(kind: str, day: date) -> Action:
    """An event as the provider sends it: every earlier price changed, and rounded to paise."""
    if kind == "split":
        return Action(day, "split", "VERIFIED", "test", Provider(scale=0.25, volume=4), shares=4)
    if kind == "demerger":  # the provider used another share of the value than the market did
        return Action(day, "demerger", "VERIFIED", "test", Provider(scale=0.95), keeps=0.9)
    return Action(day, "dividend", "VERIFIED", "test", Provider(minus=30.0), rupees=30.0)


@pytest.mark.parametrize("kind", ["split", "demerger", "dividend"])
def test_prices_before_an_event_are_put_back_as_they_were_traded(long: Tables, calendar: Calendar, config: Path, kind: str):
    s, j = long.symbols[0], 60
    a = _event(kind, long.days[j])
    p = a.provider

    def sent(symbol: str, r: Raw) -> Raw:
        old = r.day < a.date.toordinal()
        if symbol != s:
            return r
        px = {k: (lambda x: np.round((x - p.minus) * p.scale * 100 + 1e-6) / 100) for k in ("open", "high", "low", "close")}
        return edit(r, old, **px, volume=lambda v: v * p.volume)

    t = rebuilt(long, calendar, config, sent, Actions({x: ((a,) if x == s else ()) for x in long.symbols}))
    for k in ("open", "high", "low", "close", "volume"):
        np.testing.assert_allclose(getattr(t, k)[0], getattr(long, k)[0], atol=1e-9, err_msg=k)

    # Yesterday's last price on today's footing, and a factor by which any two days can be compared
    last = float(long.close[0, j - 1, -1])
    worth = {"split": 0.25, "demerger": 0.9, "dividend": 1 - 30 / last}[kind]
    assert t.before[0, j] == pytest.approx(last * worth, abs=0.0051) and t.before[0, j - 1] == long.close[0, j - 2, -1]
    np.testing.assert_allclose(t.footing[0, :j], worth)
    assert (t.footing[0, j:] == 1).all() and (t.footing[1:] == 1).all()


def test_the_price_step_of_a_month_follows_from_the_month_before(calendar: Calendar, config: Path):
    """A share trades at 600 rupees with steps of 0.05. In August 2025 it triples. Its step changes in September, not before."""
    t = invent(tuple(calendar.full_days(date(2025, 6, 2), date(2025, 9, 30))), 1, seed=2, minute_history=False)
    jump = date(2025, 8, 11).toordinal()
    level = 600 / t.close[0, 0, 0]

    def at(up: float) -> Tables:
        px = {k: (lambda x: np.round(x * level * 2) / 2) for k in ("open", "high", "low", "close")}
        return rebuilt(
            t, calendar, config, lambda s, r: edit(edit(r, r.day > 0, **px), r.day >= jump, **{k: (lambda x: x * up) for k in px})
        )

    calm, tripled = at(1), at(3)
    months = np.array([d.month for d in t.days])
    assert (
        (calm.tick == 0.05).all() and (tripled.tick[0, months < 9] == 0.05).all() and (tripled.tick[0, months == 9] == 0.1).all()
    )


def test_days_whose_prices_move_in_giant_steps_are_not_traded(long: Tables):
    """Old prices divided by ten move in steps of ten paise where a bar moves by thirty. Such bars say little."""
    usual = np.nanmedian((long.high[0] - long.low[0]) / long.close[0])
    price = float(np.nanmedian(long.close[0]))
    for share, coarse in ((checks.COARSE * 0.5, False), (checks.COARSE * 2, True)):
        step = np.full(long.step.shape, share * usual * price)
        got = checks.coarse_days(replace(long, step=step), 0)
        assert got[30:].mean() > 0.95 if coarse else got[30:].mean() < 0.05


def test_the_usual_range_of_a_bar_does_not_know_the_day_itself(long: Tables):
    """Whether a day's data are too coarse is judged by the days before it."""
    a = checks.usual_bar_range(long, 0)
    high = long.high.copy()
    high[0, 60] *= 1.05
    b = checks.usual_bar_range(replace(long, high=high), 0)
    np.testing.assert_array_equal(a[:61], b[:61])
    assert not np.array_equal(a[61:], b[61:])


def test_a_last_digit_that_was_cut_off_is_put_back(long: Tables, calendar: Calendar, config: Path):
    """The provider sent 1,197.59 for 1,197.60 in the spring of 2025."""
    a = rebuilt(long, calendar, config)
    b = rebuilt(
        long, calendar, config, lambda s, r: edit(r, np.arange(len(r)) % 7 == 0, close=lambda x: x - 0.01, low=lambda x: x - 0.01)
    )
    np.testing.assert_allclose(a.close, b.close, atol=1e-9)


def test_an_unknown_split_is_noticed_even_if_trading_starts_late(long: Tables, calendar: Calendar, config: Path):
    day = long.days[70]

    def split(s: str, r: Raw) -> Raw:
        if s != "FAKE1":
            return r
        half = lambda x: np.round(x / 2 / 0.05) * 0.05  # noqa: E731
        r = edit(r, r.day >= day.toordinal(), open=half, high=half, low=half, close=half)
        return r.take(~((r.day == day.toordinal()) & (r.minute < 600)))

    t = rebuilt(long, calendar, config, split)
    assert ("B6", "FAKE1") in rules(checks.check_history(t, Actions.none(list(t.symbols))))


def rules(problems: list) -> set[tuple[str, str]]:
    return {(p.rule, p.symbol) for p in problems if p.level == "block"}


@pytest.fixture(scope="module")
def long(calendar: Calendar) -> Tables:
    return invent(tuple(calendar.full_days(FIRST, date(2022, 7, 29))), stocks=8, seed=9)


HISTORY: dict[str, tuple[Callable[[Raw, int], Raw], str]] = {
    # an event the table does not know, not adjusted by the provider
    "split 1:10": (lambda r, d: edit(r, r.day >= d, **{k: lambda x: np.round(x / 10, 2) for k in ("open", "high", "low", "close")},
                                     volume=lambda x: x * 10), "B6"),
    "bonus 1:10": (lambda r, d: edit(r, r.day >= d, **{k: lambda x: np.round(x / 1.1, 2) for k in ("open", "high", "low", "close")}), "B6"),
    "volume on another scale": (lambda r, d: edit(r, r.day >= d, volume=lambda x: x * 10), "B7"),
    "infinite high": (lambda r, d: edit(r, bar(r, date.fromordinal(d), 5), high=np.inf), "B1"),
    "missing price": (lambda r, d: edit(r, bar(r, date.fromordinal(d), 5), close=np.nan), "B1"),
    "negative volume": (lambda r, d: edit(r, bar(r, date.fromordinal(d), 5), volume=-5.0), "B1"),
    "part of a share": (lambda r, d: edit(r, bar(r, date.fromordinal(d), 5), volume=10.5), "B1"),
    "wrong time zone": (lambda r, d: replace(r, start=r.start - 330), "B2"),
    "bars on a Sunday": (lambda r, d: replace(r, start=np.where(r.day == r.day[-1], r.start + 2 * 1440, r.start)), "B2"),
}  # fmt: skip


@pytest.mark.parametrize("kind", HISTORY)
def test_a_history_that_cannot_be_right_is_kept_out(long: Tables, calendar: Calendar, config: Path, kind: str):
    change, rule = HISTORY[kind]
    day = long.days[70].toordinal()
    raws = {s: as_raw(long, s) for s in long.symbols}
    raws["FAKE3"] = change(raws["FAKE3"], day)
    found = [p for r in raws.values() for p in checks.check_rows(r, calendar)]
    if rule not in ("B1", "B2"):
        t = rebuilt(long, calendar, config, lambda s, r: raws[s])
        found += checks.check_history(t, Actions.none(list(long.symbols))) + checks.check_days(t)
    assert rules(found) == {(rule, "FAKE3")}


def test_clean_prices_raise_nothing(long: Tables, calendar: Calendar, config: Path):
    t = rebuilt(long, calendar, config)
    found = [p for s in long.symbols for p in checks.check_rows(as_raw(long, s), calendar)]
    found += checks.check_history(t, Actions.none(list(long.symbols))) + checks.check_days(t)
    assert [p for p in found if p.level != "warn"] == []


def test_a_known_reason_lets_a_stock_in(long: Tables, calendar: Calendar, config: Path):
    day = long.days[70]
    t = rebuilt(long, calendar, config, lambda s, r: HISTORY["bonus 1:10"][0](r, day.toordinal()) if s == "FAKE3" else r)
    explained = Actions(dict.fromkeys(long.symbols, ()), {"FAKE3": (day,)})
    assert rules(checks.check_history(t, explained)) == set()
    unknown = Actions({s: () for s in long.symbols if s != "FAKE0"})
    assert ("B9", "FAKE0") in rules(checks.check_history(t, unknown))


def test_the_same_prices_twice(long: Tables, calendar: Calendar, config: Path):
    raws = {s: as_raw(long, s) for s in long.symbols}
    raws["FAKE1"] = replace(raws["FAKE0"], symbol="FAKE1")
    t = rebuilt(long, calendar, config, lambda s, r: raws[s])
    assert ("B5", "FAKE1") in rules(checks.check_days(t))


def test_volumes_must_fit_the_table_of_splits(config: Path, calendar: Calendar):
    a = load_actions(config / "corporate_actions.yaml")
    days = tuple(calendar.full_days(date(2025, 6, 2), date(2025, 6, 30)))
    raw = replace(as_raw(invent(days, 1, seed=1), "FAKE0"), symbol="BAJFINANCE")
    before = raw.day < date(2025, 6, 16).toordinal()
    good = edit(raw, before, volume=lambda x: x * 10)
    assert checks.check_actions(good, a) == [] and rules(checks.check_actions(raw, a)) == {("B9", "BAJFINANCE")}


# --- the file store --------------------------------------------------------------------------------------------------


class Service:
    """Stands in for the price service. `change` rewrites what it answers from now on."""

    name = "upstox"

    def __init__(self, t: Tables):
        self.raws = {s: as_raw(t, s) for s in t.symbols}
        self.asked: list[tuple[str, date, date]] = []

    def history(self, symbol: str, first: date, last: date, minutes: int) -> tuple[Raw, Pieces]:
        self.asked.append((symbol, first, last))
        return self.raws[symbol].between(first, last), Pieces(1, 0)


@pytest.fixture
def store(tmp_path: Path, calendar: Calendar) -> History:
    return History(tmp_path / "history", calendar)


def test_refresh_adds_only_new_days(store: History, small: Tables):
    s = Service(small)
    assert store.refresh(s, "FAKE0", 5, FIRST, small.days[40]) == "new"
    assert store.refresh(s, "FAKE0", 5, FIRST, small.days[40]) == "unchanged"
    assert store.refresh(s, "FAKE0", 5, FIRST, small.days[45]) == "added"
    got = store.have("FAKE0", 5)
    assert got is not None and same(got, s.raws["FAKE0"].between(FIRST, small.days[45]))
    assert s.asked[-1][1] == small.days[36] and [d["how"] for d in store.about("FAKE0", 5)["downloads"]] == ["new", "added"]


@pytest.mark.parametrize("event", ["bonus", "dividend", "volume", "one bar"])
def test_a_rewritten_history_is_loaded_again(store: History, small: Tables, event: str):
    s = Service(small)
    store.refresh(s, "FAKE0", 5, FIRST, small.days[40])
    old, raw = store.have("FAKE0", 5), s.raws["FAKE0"]
    before = raw.day < small.days[43].toordinal()
    prices = ("open", "high", "low", "close")
    s.raws["FAKE0"] = {
        "bonus": lambda: edit(
            raw, before, **{k: lambda x: np.round(x / 1.1, 2) for k in prices}, volume=lambda x: np.round(x * 1.1)
        ),
        "dividend": lambda: edit(raw, before, **{k: lambda x: x - 3.6 for k in prices}),
        "volume": lambda: edit(raw, before, volume=lambda x: x * 2),
        "one bar": lambda: edit(raw, bar(raw, small.days[39], 3), close=lambda x: x + 0.05),
    }[event]()
    assert store.refresh(s, "FAKE0", 5, FIRST, small.days[45]) == "rewritten"
    now = store.have("FAKE0", 5)
    assert now is not None and same(now, s.raws["FAKE0"].between(FIRST, small.days[45]))  # one scale throughout
    kept = list((store.root / "replaced").glob("*.parquet"))
    assert old is not None and len(kept) == 1 and same(read_raw(kept[0], "FAKE0", 5), old)


def test_a_file_that_begins_too_late_gets_its_beginning(store: History, small: Tables):
    """First only a short period was asked for. Later the service had no old prices for a while, and then had them again."""
    service = Service(small)
    whole = service.raws["FAKE0"]
    store.refresh(service, "FAKE0", 5, small.days[25], small.days[30])
    service.raws["FAKE0"] = whole.between(small.days[25], small.days[-1])
    assert store.refresh(service, "FAKE0", 5, small.days[0], small.days[30]) == "added"
    got = store.have("FAKE0", 5)
    assert got is not None and int(got.day[0]) == small.days[25].toordinal()
    service.raws["FAKE0"] = whole
    assert store.refresh(service, "FAKE0", 5, small.days[0], small.days[30]) == "added"
    got = store.have("FAKE0", 5)
    assert got is not None and same(got, whole.between(small.days[0], small.days[30]))


def test_a_share_that_was_listed_later_is_accepted(store: History, small: Tables):
    service = Service(small)
    service.raws["FAKE0"] = service.raws["FAKE0"].between(small.days[20], small.days[-1])
    store.refresh(service, "FAKE0", 5, small.days[0], small.days[30])
    for _ in range(3):
        store.refresh(service, "FAKE0", 5, small.days[0], small.days[30])
    n = len(service.asked)
    assert store.refresh(service, "FAKE0", 5, small.days[0], small.days[30]) == "unchanged" and len(service.asked) == n


def test_holes_are_asked_again_a_few_times(store: History, small: Tables):
    """One session without prices and one with a third of its bars. The service has them a week later."""
    whole = as_raw(small, "FAKE0")
    gone, thin = small.days[12], small.days[15]
    holes = whole.take((whole.day != gone.toordinal()) & ~((whole.day == thin.toordinal()) & (whole.minute > 700)))
    service, better = Service(small), Service(small)
    service.raws["FAKE0"] = holes
    assert store.refresh(service, "FAKE0", 5, small.days[0], small.days[30]) == "new"
    note = store.about("FAKE0", 5)
    assert note["absent"] == [gone.isoformat()] and note["short"] == [thin.isoformat()]
    for k in range(3):  # still nothing: asked three times, then accepted
        store.refresh(service, "FAKE0", 5, small.days[0], small.days[31 + k])
    asked = len(service.asked)
    assert store.refresh(service, "FAKE0", 5, small.days[0], small.days[33]) == "unchanged" and len(service.asked) == asked
    assert store.about("FAKE0", 5)["asked_again"] == {gone.isoformat(): 3, thin.isoformat(): 3}
    other = History(store.root / "b", store.calendar)
    other.refresh(service, "FAKE0", 5, small.days[0], small.days[30])
    assert other.refresh(better, "FAKE0", 5, small.days[0], small.days[30]) == "added"
    got = other.have("FAKE0", 5)
    assert got is not None and same(got, whole.between(small.days[0], small.days[30]))
    assert other.about("FAKE0", 5)["absent"] == [] and other.about("FAKE0", 5)["short"] == []


def test_a_hole_is_refused_and_the_old_file_stays(store: History, small: Tables):
    s = Service(small)
    store.refresh(s, "FAKE0", 5, FIRST, small.days[20])
    raw = s.raws["FAKE0"]
    s.raws["FAKE0"] = raw.take((raw.day <= small.days[20].toordinal()) | (raw.day > small.days[40].toordinal()))
    with pytest.raises(DataError, match="trading days are missing"):
        store.refresh(s, "FAKE0", 5, FIRST, small.days[-1])
    got = store.have("FAKE0", 5)
    assert got is not None and same(got, raw.between(FIRST, small.days[20]))


def test_files_of_the_first_version_are_copied_not_moved(store: History, small: Tables, tmp_path: Path):
    old = tmp_path / "old"
    old.mkdir()
    for s, meta in (("FAKE0", {"asked_from": "2022-01-01"}), ("FAKE1", {})):
        write_raw(old / f"{s}_5m.parquet", as_raw(small, s))
        (old / f"{s}_5m.json").write_text(json.dumps({"symbol": s, "source": "upstox+yahoo", **meta}))
    before = {p.name: p.read_bytes() for p in old.iterdir()}
    assert store.adopt(old) == ["FAKE0"] and store.adopt(old) == []  # the second has no mark of a complete answer
    assert {p.name: p.read_bytes() for p in old.iterdir()} == before
    assert store.about("FAKE0", 5)["source"] == "upstox" and store.symbols(5) == ["FAKE0"]


# --- fixed datasets --------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def frozen(tmp_path_factory: pytest.TempPathFactory, config: Path) -> tuple[Datasets, str, dict[str, Raw]]:
    """Eight invented stocks under real names, December 2025 and January 2026, so that both periods have days."""
    names = ("ASIANPAINT", "AXISBANK", "BHARTIARTL", "ICICIBANK", "INFY", "LT", "MARUTI", "TCS")
    cal = load_calendar(config / "calendar.yaml")
    t = invent(tuple(cal.full_days(date(2022, 1, 3), date(2026, 1, 30))), len(names), seed=3, minute_history=False)
    raws = {n: replace(as_raw(t, f"FAKE{i}"), symbol=n) for i, n in enumerate(names)}
    d = Datasets(tmp_path_factory.mktemp("sets"))
    return d, d.freeze(raws, config, {n: {"source": "invented"} for n in names}, date(2026, 1, 30)), raws


def test_the_same_contents_have_the_same_name(frozen: tuple[Datasets, str, dict[str, Raw]], config: Path, tmp_path: Path):
    d, i, raws = frozen
    again = Datasets(tmp_path).freeze(dict(reversed(raws.items())), config, {}, date(2026, 1, 30))
    assert again == i and d.freeze(raws, config, {}, date(2026, 1, 30)) == i
    other = {**raws, "TCS": edit(raws["TCS"], np.array([500]), volume=lambda x: x + 1)}
    assert Datasets(tmp_path).freeze(other, config, {}, date(2026, 1, 30)) != i


def test_development_days_only(frozen: tuple[Datasets, str, dict[str, Raw]], config: Path):
    d, i, _ = frozen
    s = d.load(i)
    plan = load_plan(config / "research.yaml")
    assert s.tables.days[-1] <= plan.development[1] and len(s.tables.days) == 986
    assert s.manifest["sessions"] == {"development": 986, "holdout": 20, "forward": 0}
    with pytest.raises(HoldoutLocked):
        d.load(i, "holdout")

    asked: list[str] = []

    class Open:
        def admit(self, dataset_id: str) -> None:
            asked.append(dataset_id)

    whole = d.load(i, "holdout", Open())
    assert asked == [i] and len(whole.tables.days) == 1006
    np.testing.assert_array_equal(whole.tables.close[:, :986], s.tables.close)


@pytest.mark.parametrize("what", ["price", "manifest", "coverage", "table", "cut"])
def test_a_changed_dataset_is_refused(frozen: tuple[Datasets, str, dict[str, Raw]], tmp_path: Path, what: str):
    d, i, _ = frozen
    shutil.copytree(d.root / i, tmp_path / i)
    folder = tmp_path / i
    if what == "price":
        with np.load(folder / "development.npz") as z:
            arrays = {k: z[k] for k in z.files}
        arrays["close"][0, 100, 3] += 1
        np.savez_compressed(folder / "development.npz", **arrays)
    elif what == "manifest":
        m = json.loads((folder / "manifest.json").read_text())
        m["contents"]["symbols"] = m["contents"]["symbols"][:-1]
        (folder / "manifest.json").write_text(json.dumps(m))
    elif what == "coverage":  # a better looking stock list without the prices to go with it
        m = json.loads((folder / "manifest.json").read_text())
        m["coverage"]["share"] = 1.0
        (folder / "manifest.json").write_text(json.dumps(m))
    elif what == "table":
        (folder / "stocks.yaml").write_text((folder / "stocks.yaml").read_text().replace("Finance", "Banks"))
    else:
        p = folder / "development.npz"
        p.write_bytes(p.read_bytes()[:100_000])
    with pytest.raises(DataError):
        Datasets(tmp_path).load(i)
    assert [m["id"] for m in Datasets(tmp_path).all()] == [i]


def test_a_damaged_dataset_is_not_taken_for_the_same_one(
    frozen: tuple[Datasets, str, dict[str, Raw]], config: Path, tmp_path: Path
):
    d, i, raws = frozen
    shutil.copytree(d.root / i, tmp_path / i)
    p = tmp_path / i / "holdout.npz"
    p.write_bytes(p.read_bytes()[:50_000])
    with pytest.raises(DataError, match="damaged"):
        Datasets(tmp_path).freeze(raws, config, {}, date(2026, 1, 30))
    with pytest.raises(DataError, match="no period"):
        d.load(i, "forward")  # type: ignore[arg-type]


def test_line_ends_of_the_settings_do_not_matter(frozen: tuple[Datasets, str, dict[str, Raw]], config: Path, tmp_path: Path):
    _, i, raws = frozen
    shutil.copytree(config, tmp_path / "config")
    for f in (tmp_path / "config").glob("*.yaml"):
        f.write_bytes(f.read_bytes().replace(b"\n", b"\r\n"))
    assert Datasets(tmp_path / "sets").freeze(raws, tmp_path / "config", {}, date(2026, 1, 30)) == i


def test_locked_days_never_reach_back(frozen: tuple[Datasets, str, dict[str, Raw]], config: Path, tmp_path: Path):
    """An unexplained jump in January 2026 ends trading in the stock from there on. Development stays as it was, and only who may
    see the locked days learns of it."""
    _, _, raws = frozen
    x = raws["TCS"]
    after = x.day >= date(2026, 1, 20).toordinal()
    fallen = edit(x, after, **{k: lambda v: np.round(v * 0.85 / 0.05) * 0.05 for k in ("open", "high", "low", "close")})
    early = edit(
        x,
        x.day < date(2024, 1, 20).toordinal(),
        **{k: lambda v: np.round(v * 0.85 / 0.05) * 0.05 for k in ("open", "high", "low", "close")},
    )
    d = Datasets(tmp_path)
    i = d.freeze({**raws, "TCS": fallen}, config, {}, date(2026, 1, 30))
    m = d.manifest(i)
    assert m["left_out"] == {} and m["findings_on_later_days"] >= 1
    assert not any(day >= "2026" for p in m["problems"] for day in p["days"])

    class Open:
        def admit(self, dataset_id: str) -> None: ...

    dev, whole = d.load(i), d.load(i, "holdout", Open())
    k = whole.tables.stock("TCS")
    cut = whole.tables.days.index(date(2026, 1, 20))
    assert (whole.tables.fault[k, cut:] == 0).all() and (whole.tables.fault[k, :cut] == NO_FAULT).all()
    assert any(p.rule == "B6" and p.level == "stop" and p.days[0] == date(2026, 1, 20) for p in whole.problems)
    assert not any(p.rule == "B6" for p in dev.problems)
    assert "TCS" in d.manifest(d.freeze({**raws, "TCS": early}, config, {}, date(2026, 1, 30)))["left_out"]


def test_a_change_of_trading_can_be_explained(long: Tables, calendar: Calendar, config: Path):
    t = rebuilt(
        long,
        calendar,
        config,
        lambda s, r: edit(r, r.day >= long.days[60].toordinal(), volume=lambda v: v * 8) if s == "FAKE1" else r,
    )
    known = Actions.none(list(t.symbols))
    assert ("B7", "FAKE1") in rules(checks.check_history(t, known))
    told = replace(known, explained_trading={"FAKE1": (long.days[60],)})
    assert ("B7", "FAKE1") not in rules(checks.check_history(t, told))


def test_what_is_missing_is_named(frozen: tuple[Datasets, str, dict[str, Raw]], config: Path, tmp_path: Path):
    _, _, raws = frozen
    bad = {**raws, "INFY": edit(raws["INFY"], np.array([7]), high=np.inf), "WIPRO": replace(raws["TCS"], symbol="WIPRO")}
    d = Datasets(tmp_path)
    m = d.manifest(d.freeze(bad, config, {}, date(2026, 1, 30)))
    assert set(m["left_out"]) == {"INFY", "WIPRO"} and "INFY" not in m["contents"]["symbols"]
    assert (
        m["coverage"]["share"] < 0.2
        and "HDFC" in m["coverage"]["never_available"]
        and m["coverage"]["absent_stocks"]["RELIANCE"] > 900
    )


# --- invented markets ------------------------------------------------------------------------------------------------


def test_invented_prices_are_possible_and_repeatable(small: Tables):
    assert (small.high >= np.maximum(small.open, small.close)).all() and (small.low <= np.minimum(small.open, small.close)).all()
    assert small.late is not None and (small.late.high <= small.high).all() and (small.late.low >= small.low).all()
    np.testing.assert_array_equal(invent(small.days, stocks=6, seed=5).close, small.close)
    assert (invent(small.days, stocks=6, seed=6).close != small.close).any()


def test_a_planted_pattern_is_there(calendar: Calendar):
    """After a close outside the first 15 minutes the price drifts on by the planted amount, and by nothing without it."""
    days = tuple(calendar.full_days(FIRST, date(2023, 6, 30)))

    def after_breakout(t: Tables) -> float:
        top, bottom = t.high[:, :, :3].max(2, keepdims=True), t.low[:, :, :3].min(2, keepdims=True)
        way = np.where(t.close > top, 1, np.where(t.close < bottom, -1, 0))
        way[:, :, :3] = way[:, :, 60:] = 0
        i, j = np.nonzero(way.any(2))
        k = (way != 0).argmax(2)[i, j]
        return float((way[i, j, k] * (t.close[i, j, k + 12] / t.open[i, j, k + 1] - 1)).mean() * 1e4)

    assert abs(after_breakout(invent(days, 10, seed=4))) < 3
    assert after_breakout(invent(days, 10, seed=4, planted=Planted(20))) == pytest.approx(20, abs=5)
    assert after_breakout(invent(days, 10, seed=4, planted=Planted(20, fade=True))) == pytest.approx(-20, abs=5)


def test_session_shape_is_as_long_as_a_day(small: Tables):
    assert small.close.shape == (6, 60, SLOTS) and small.span(3, 9).days == small.days[3:9]
    assert small.only(("FAKE4", "FAKE1")).close[1, 5, 5] == small.close[1, 5, 5]
    assert timedelta(days=1) + small.days[0] == small.days[1]
