"""The price service, played by a stand-in that behaves well, badly and strangely."""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from email.utils import format_datetime
from typing import Any

import numpy as np
import pytest

from truthchecker.core.errors import DataError
from truthchecker.core.sessions import Calendar
from truthchecker.data.markets import as_raw, invent
from truthchecker.data.raw import EPOCH, Raw
from truthchecker.data.upstream import INSTRUMENTS, Limiter, Upstox, Web

LIST = [{"segment": "NSE_EQ", "instrument_type": "EQ", "trading_symbol": "M&M", "instrument_key": "NSE_EQ|INE101A01026"}]


def candles(raw: Raw) -> list[list[Any]]:
    out = []
    for i in range(len(raw) - 1, -1, -1):  # newest first, as the real service does
        d = date.fromordinal(int(raw.start[i] // 1440 + EPOCH))
        m = int(raw.start[i] % 1440)
        t = f"{d}T{m // 60:02d}:{m % 60:02d}:00+05:30"
        out.append([t, raw.open[i], raw.high[i], raw.low[i], raw.close[i], int(raw.volume[i]), 0])
    return out


class Fake:
    def __init__(self, raw: Raw):
        self.raw, self.urls = raw, []
        self.answer: Callable[[str, dict[str, Any]], tuple[int, bytes]] = lambda url, body: (200, json.dumps(body).encode())

    def __call__(self, url: str) -> tuple[int, bytes]:
        self.urls.append(url)
        if url == INSTRUMENTS:
            return 200, json.dumps(LIST).encode()
        m = re.search(r"/minutes/5/(\d{4}-\d\d-\d\d)/(\d{4}-\d\d-\d\d)$", url)
        assert m and "/NSE_EQ%7CINE101A01026/" in url
        part = self.raw.between(date.fromisoformat(m[2]), date.fromisoformat(m[1]))
        return self.answer(url, {"status": "success", "data": {"candles": candles(part)}})


@pytest.fixture(scope="module")
def year(calendar: Calendar) -> Raw:
    return as_raw(invent(tuple(calendar.full_days(date(2022, 6, 1), date(2022, 12, 30))), 1, seed=8), "FAKE0")


def service(fake: Fake) -> Upstox:
    return Upstox(fake, sleep=lambda s: None, limiter=Limiter(((10**6, 1.0),), sleep=lambda s: None))


def test_history_comes_in_pieces_and_whole(year: Raw):
    f = Fake(year)
    got, pieces = service(f).history("M&M", date(2022, 6, 1), date(2022, 12, 30), 5)
    np.testing.assert_array_equal(got.start, year.start)
    np.testing.assert_array_equal(got.close, year.close)
    assert pieces.asked == 8 and pieces.empty == 0 and got.symbol == "M&M"
    spans = [re.findall(r"\d{4}-\d\d-\d\d", u) for u in f.urls[1:]]
    assert all((date.fromisoformat(b) - date.fromisoformat(a)).days <= 34 for b, a in spans)


@pytest.mark.parametrize("first", [date(2022, 6, 1) + timedelta(days=k) for k in range(28)])
def test_the_first_days_never_depend_on_the_day_of_the_download(year: Raw, first: date):
    got, _ = service(Fake(year)).history("M&M", first, date(2022, 12, 30), 5)
    np.testing.assert_array_equal(got.start, year.between(first, date(2022, 12, 30)).start)


def test_before_a_stock_was_listed_there_is_nothing(year: Raw):
    f = Fake(year)
    got, pieces = service(f).history("M&M", date(2022, 1, 1), date(2022, 12, 30), 5)
    np.testing.assert_array_equal(got.start, year.start)
    assert pieces.asked == 13 and pieces.empty == 5  # asked to the very start, so a long gap cannot hide older prices


@pytest.mark.parametrize("gone", ["/2022-10-07/", "/2022-10"])  # one piece, two pieces
def test_an_empty_piece_in_the_middle_is_an_error(year: Raw, gone: str):
    f = Fake(year)
    f.answer = lambda url, body: (
        200,
        json.dumps({"status": "success", "data": {"candles": [] if gone in url else body["data"]["candles"]}}).encode(),
    )
    with pytest.raises(DataError, match="left out prices"):
        service(f).history("M&M", date(2022, 6, 1), date(2022, 12, 30), 5)


@pytest.mark.parametrize("body", [
    b"<html>busy</html>", b"[]", b'{"status": "error"}', b'{"status": "success"}', b'{"status":"success","data":{"candles":[["x"]]}}',
    b'{"status":"success","data":{"candles":[["2022-12-30T09:15:00Z",1,1,1,1,1,0]]}}',
    b'{"status":"success","data":{"candles":[["2022-12-30T09:15:00+05:30","1",1,1,1,1,0]]}}',
    b'{"status":"success","data":{"candles":[["2022-12-30T09:15:00+05:30",1,1,1,null,1,0]]}}',
    b'{"status":"success","data":{"candles":[["2022-12-30T09:15:00+05:30",1,1,1,1,1,0],["2022-12-30T09:15:00+05:30",1,1,1,1,1,0]]}}',
])  # fmt: skip
def test_strange_answers_are_errors(year: Raw, body: bytes):
    f = Fake(year)
    f.answer = lambda url, _: (200, body)
    with pytest.raises(DataError):
        service(f).history("M&M", date(2022, 12, 1), date(2022, 12, 30), 5)


def test_a_busy_service_is_asked_again(year: Raw):
    f, bad = Fake(year), [429, 503]
    f.answer = lambda url, body: (bad.pop(), b"") if bad else (200, json.dumps(body).encode())
    got, _ = service(f).history("M&M", date(2022, 12, 1), date(2022, 12, 30), 5)
    assert len(got) == 75 * 22 and not bad
    f.answer = lambda url, body: (404, b"")
    n = len(f.urls)
    with pytest.raises(DataError, match="HTTP 404"):
        service(f).history("M&M", date(2022, 12, 1), date(2022, 12, 30), 5)
    assert len(f.urls) == n + 2  # the list of stocks and one try
    with pytest.raises(DataError, match="not in the service's list"):
        service(f).history("TCS", date(2022, 12, 1), date(2022, 12, 30), 5)


def test_all_threads_keep_quiet_when_the_service_asks_to_slow_down():
    now = [0.0]

    def nap(seconds: float) -> None:
        now[0] += seconds

    limit = Limiter(clock=lambda: now[0], sleep=nap)
    limit.wait()
    limit.pause(40)
    limit.pause(10)  # a shorter one does not cut the longer one
    limit.wait()
    assert now[0] == pytest.approx(40)


@pytest.mark.parametrize("k, wrong", [(1, -5.0), (2, float("nan")), (3, 0), (4, float("inf")), (5, -7)])
def test_impossible_numbers_are_refused(year: Raw, k: int, wrong: float):
    f = Fake(year)

    def spoil(url: str, body: dict) -> tuple[int, bytes]:
        body["data"]["candles"][3][k] = wrong
        return 200, json.dumps(body).encode()

    f.answer = spoil
    with pytest.raises(DataError, match="cannot be"):
        service(f).history("M&M", date(2022, 12, 1), date(2022, 12, 30), 5)


def test_requests_carry_nothing_private(year: Raw):
    f = Fake(year)
    service(f).history("M&M", date(2022, 12, 1), date(2022, 12, 30), 5)
    assert all(u.startswith(("https://api.upstox.com/", "https://assets.upstox.com/")) and "?" not in u for u in f.urls)


def test_limits_hold_over_every_window():
    now = [0.0]

    def sleep(s: float) -> None:
        now[0] += s

    lim, sent = Limiter(((12, 1.0), (400, 60.0), (1900, 1800.0)), clock=lambda: now[0], sleep=sleep), []
    for _ in range(4000):
        lim.wait()
        sent.append(now[0])
        now[0] += 0.01
    t = np.array(sent)
    for n, span in ((50, 1.0), (500, 60.0), (2000, 1800.0)):  # the service's own limits
        assert (np.searchsorted(t, t + span, side="left") - np.arange(len(t))).max() <= n


@pytest.mark.parametrize("off, cached, expected", [(0.0, 0, 0.0), (600.0, 0, 600.0), (-400.0, 0, -400.0), (600.0, 30, 600.0)])
def test_the_clock_is_corrected_by_the_server(off: float, cached: float, expected: float):
    """`off`: how far this PC is behind. Some answers come from a cache and carry an old time."""
    w, pc = Web(), 1_790_000_000.0
    for k in range(12):
        true = pc + off - (cached if k % 3 else 0)
        stamp = format_datetime(datetime.fromtimestamp(int(true), UTC), usegmt=True)
        w.note_time(stamp, pc - 0.1, pc + 0.1)
        pc += 7.3
    assert w.clock_offset == pytest.approx(expected, abs=1)
