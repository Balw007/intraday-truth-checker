from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Literal

import numpy as np
import pytest

from truthchecker.core import hashing
from truthchecker.core.actions import load_actions
from truthchecker.core.errors import ConfigError, DataError
from truthchecker.core.sessions import SHORT, Calendar
from truthchecker.core.settings import Clock, build, parse_yaml
from truthchecker.core.ticks import load_ticks
from truthchecker.core.universe import check_symbol, load_universe

# --- strict settings -------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Inner:
    at: Clock
    share: float


@dataclass(frozen=True)
class Outer:
    name: str
    count: int
    day: date
    inner: Inner
    mode: Literal["a", "b"] = "a"
    tags: tuple[str, ...] = ()
    limit: float | None = None


GOOD = 'name: x\ncount: 3\nday: 2026-01-05\ninner: {at: "09:15", share: 1}\n'


def test_settings_are_read_with_types():
    s = build(Outer, parse_yaml(GOOD + "tags: [u, v]\nlimit: 2\n", "f"), "f")
    assert s == Outer("x", 3, date(2026, 1, 5), Inner(Clock(555), 1.0), "a", ("u", "v"), 2.0)


@pytest.mark.parametrize("text, tells", [
    (GOOD + "extra: 1\n", "unknown 'extra'"),
    (GOOD.replace("count: 3\n", ""), "'count' is missing"),
    (GOOD.replace("count: 3", "count: 3.5"), "whole number"),
    (GOOD.replace("count: 3", "count: true"), "whole number"),
    (GOOD.replace("share: 1", "share: .inf"), "expected a number"),
    (GOOD.replace('"09:15"', "14:30"), "expected a time"),  # without quotes YAML reads this as the number 870
    (GOOD.replace("2026-01-05", "soon"), "expected a date"),
    (GOOD + "mode: c\n", "is not one of a, b"),
    (GOOD + "count: 4\n", "there twice"),
    (GOOD + "tags: &t [u]\nlimit: *t\n", "anchors and aliases"),
    ("- 1\n- 2\n", "expected names with values"),
    ("a: !!python/object/apply:os.system ['true']\n", "not readable"),
    ("a: [1, 2\n", "not readable"),
])  # fmt: skip
def test_settings_refuse_what_is_not_right(text: str, tells: str):
    with pytest.raises(ConfigError, match=tells):
        build(Outer, parse_yaml(text, "f"), "f")


# --- fingerprints ----------------------------------------------------------------------------------------------------


def test_fingerprints_do_not_depend_on_order_or_number_type():
    a = {"b": 1, "a": [1.0, np.float64(2.5), date(2026, 1, 1)], "c": {"y": None, "x": (1, 2)}}
    b = {"c": {"x": [1, 2], "y": None}, "a": [np.int64(1), 2.5, "2026-01-01"], "b": 1.0}
    assert hashing.digest(a) == hashing.digest(b) != hashing.digest({**b, "b": 2})


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), object()])
def test_fingerprints_refuse_what_has_no_single_form(bad: object):
    with pytest.raises((ValueError, TypeError)):
        hashing.digest({"x": bad})


def test_array_and_tree_fingerprints(tmp_path: Path):
    x = np.arange(6).reshape(2, 3)
    assert hashing.digest_arrays({"x": x}) == hashing.digest_arrays({"x": x.copy(order="F")})
    assert hashing.digest_arrays({"x": x}) != hashing.digest_arrays({"x": x.reshape(3, 2)})
    assert hashing.digest_arrays({"x": x}) != hashing.digest_arrays({"x": x.astype(np.int32)})
    for name, end in (("unix", b"\n"), ("windows", b"\r\n")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "a.py").write_bytes(b"x = 1" + end)
    assert hashing.digest_tree(tmp_path / "unix") == hashing.digest_tree(tmp_path / "windows")


# --- the exchange ----------------------------------------------------------------------------------------------------


def test_calendar_has_every_session_of_five_years(calendar: Calendar):
    """The number of sessions a year that the 20 price files really hold, evening sessions included."""
    years = {y: len(calendar.sessions(date(y, 1, 1), date(y, 12, 31))) for y in range(2022, 2026)}
    assert years == {2022: 248, 2023: 246, 2024: 249, 2025: 249}
    assert len(calendar.sessions(date(2026, 1, 1), date(2026, 12, 24))) == 243
    assert len(calendar.full_days(date(2022, 1, 3), date(2025, 12, 31))) == 986


def test_calendar_knows_special_days(calendar: Calendar):
    assert calendar.why_closed(date(2026, 12, 25)) == "Christmas"
    assert calendar.why_closed(date(2026, 12, 27)) == "weekend"
    assert calendar.next_full_day(date(2026, 12, 24)) == date(2026, 12, 28)
    budget, diwali = calendar.session(date(2025, 2, 1)), calendar.session(date(2025, 10, 21))
    assert budget and budget.kind == "full" and budget.day.weekday() == 5
    assert diwali and diwali.kind == SHORT and sorted(calendar.minutes(diwali.day)) == list(range(825, 885, 5))
    assert [calendar.minutes(d)[915] for d in (date(2026, 7, 31), date(2026, 8, 3), date(2026, 12, 7))] == [
        "trade",
        "quiet",
        "trade",
    ]
    assert calendar.minutes(date(2026, 12, 8))[935] == "auction"
    with pytest.raises(DataError):
        calendar.session(date(2028, 1, 3))


def test_ticks_follow_the_two_changes(config: Path):
    t = load_ticks(config / "ticks.yaml")
    price = [100, 250, 1000, 1000.05, 5000.5, 10001, 25000]
    assert t.of(date(2024, 6, 7), price).tolist() == [0.05] * 7
    assert t.of(date(2024, 6, 10), price).tolist() == [0.01] + [0.05] * 6
    assert t.of(date(2025, 4, 15), price).tolist() == [0.01, 0.05, 0.05, 0.1, 0.5, 1.0, 5.0]


def test_stock_list_changes_with_the_index(config: Path):
    u = load_universe(config / "stocks.yaml")
    assert len(u.on(date(2022, 1, 3))) == 49 and "HDFC" in u.missing  # the fiftieth has no prices any more
    assert len(u.on(date(2023, 7, 13))) == 50 == len(u.on(date(2026, 12, 24)))
    assert u.has("WIPRO", date(2026, 9, 29)) and not u.has("WIPRO", date(2026, 9, 30))
    for bad in ("../../x", "a", "", "X" * 30, "A B"):
        with pytest.raises(ConfigError):
            check_symbol(bad)


@pytest.mark.parametrize("symbol, day, in_file, traded", [
    ("TATASTEEL", date(2023, 6, 22), 107.60, 111.20),
    ("ONGC", date(2022, 11, 21), 130.25, 136.00),
    ("POWERGRID", date(2022, 9, 26), 136.20, 186.35),
    ("RELIANCE", date(2023, 7, 19), 1361.20, 2856.00),
    ("BAJFINANCE", date(2025, 6, 13), 934.00, 9340.00),
    ("KOTAKBANK", date(2026, 1, 13), 426.40, 2132.00),
    ("HDFCBANK", date(2025, 8, 26), 963.90, 963.90),  # the day of the bonus itself is on the new footing
])  # fmt: skip
def test_published_prices_come_back(config: Path, symbol: str, day: date, in_file: float, traded: float):
    """The provider's changed history turned into the prices that newspapers printed at the time."""
    a = load_actions(config / "corporate_actions.yaml")
    price, _ = a.as_traded(symbol, np.array([day.toordinal()]), np.array([[in_file]]), np.array([[1.0]]))
    assert price[0, 0] == pytest.approx(traded, abs=0.07)


def test_footing_only_knows_events_in_between(config: Path):
    a = load_actions(config / "corporate_actions.yaml")
    days = np.array([d.toordinal() for d in (date(2025, 6, 12), date(2025, 6, 13), date(2025, 6, 16), date(2025, 6, 17))])
    f = a.footing("BAJFINANCE", days, np.array([9300.0, 9340.0, 950.0, 940.0]))
    assert 9340 * f[1] / f[2] == pytest.approx(934.0) and f[0] == f[1] and f[2] == f[3]
    early = a.footing("BAJFINANCE", days[:2], np.array([9300.0, 9340.0]))
    assert early.tolist() == [1, 1]  # an event after the last day changes nothing
