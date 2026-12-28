"""NSE prices from Upstox's public candle endpoints. Plain requests: no account, login, key or order of any kind.

Documented (read 27 December 2026): one- and five-minute bars since January 2022, one month per request; at most 50 requests a
second, 500 a minute and 2,000 in 30 minutes, and access can be suspended for going over
(https://upstox.com/developer/api-documentation/v3/get-historical-candle-data, .../rate-limiting). Upstox staff wrote that these
endpoints are open without a login (https://community.upstox.com/t/critical-security-bug-v3-historical-intraday-data-not-protected/14072);
its policy speaks of private use. The prices are for the owner of this PC only and are never passed on.
"""

from __future__ import annotations

import contextlib
import gzip
import json
import statistics
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import date, datetime, timedelta
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import quote

import numpy as np

from truthchecker.core.errors import DataError
from truthchecker.data.history import Pieces
from truthchecker.data.raw import EPOCH, Raw, empty

API = "https://api.upstox.com/v3/historical-candle"
INSTRUMENTS = "https://assets.upstox.com/market-quote/instruments/exchange/NSE.json.gz"
FIRST_DAY = date(2022, 1, 1)
PIECE_DAYS = 28
_AGAIN = {429, 500, 502, 503, 504}


class Limiter:
    """Holds requests back so that all threads together stay under every limit of the service."""

    def __init__(
        self,
        limits: tuple[tuple[int, float], ...] = ((12, 1.0), (400, 60.0), (1900, 1800.0)),
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self._limits, self._clock, self._sleep = limits, clock, sleep
        self._sent: deque[float] = deque(maxlen=max(n for n, _ in limits))
        self._quiet_until = float("-inf")
        self._lock = threading.Lock()
        self.on_wait: Callable[[float], None] = lambda seconds: None  # told about waits longer than a few seconds

    def pause(self, seconds: float) -> None:
        """The service asked to slow down, so every thread stays quiet for a while."""
        with self._lock:
            self._quiet_until = max(self._quiet_until, self._clock() + seconds)

    def _hold(self) -> float:
        now, sent = self._clock(), self._sent
        full = max((sent[-n] + span - now for n, span in self._limits if len(sent) >= n), default=0.0)
        return max(full, self._quiet_until - now)

    def wait(self) -> None:
        while True:
            with self._lock:
                hold = self._hold()
                if hold <= 0:
                    self._sent.append(self._clock())
                    return
            if hold > 5:
                self.on_wait(hold)
            self._sleep(min(hold, 15.0))


class Web:
    """Downloads over HTTPS. Also learns how far this PC's clock is from the server's."""

    def __init__(self, timeout: float = 20.0) -> None:
        self._local = threading.local()  # a connection is reused within a thread
        self._offsets: deque[float] = deque(maxlen=50)
        self._timeout = timeout

    def __call__(self, url: str) -> tuple[int, bytes]:
        import requests

        if not hasattr(self._local, "session"):
            self._local.session = requests.Session()
            self._local.session.headers.update({"Accept": "application/json", "User-Agent": "truthchecker/3.0"})
        asked = time.time()
        r = self._local.session.get(url, timeout=self._timeout)
        self.note_time(r.headers.get("Date"), asked, time.time())
        return int(r.status_code), bytes(r.content)

    def note_time(self, stamp: str | None, asked: float, answered: float) -> None:
        if stamp is None or answered - asked > 4:
            return
        try:
            server = parsedate_to_datetime(stamp).timestamp() + 0.5  # the header holds whole seconds only
        except (TypeError, ValueError):
            return
        self._offsets.append(server - (asked + answered) / 2)

    def forget_time(self) -> None:
        self._offsets.clear()

    @property
    def clock_offset(self) -> float:
        """Seconds to add to this PC's clock. A cached answer carries an old time, so the newest times count: the largest
        offsets of the last answers. Below two seconds is noise."""
        if len(self._offsets) < 3:
            return 0.0
        top = statistics.median(sorted(self._offsets)[-3:])
        return top if abs(top) >= 2 else 0.0


class Upstox:
    name = "upstox"

    def __init__(
        self,
        get: Callable[[str], tuple[int, bytes]] | None = None,
        sleep: Callable[[float], None] = time.sleep,
        limiter: Limiter | None = None,
    ):
        self._get: Callable[[str], tuple[int, bytes]] = get or Web()
        self._sleep = sleep
        self.limiter = limiter or Limiter(sleep=sleep)
        self._keys: dict[str, str] | None = None
        self._keys_lock = threading.Lock()

    @property
    def clock_offset(self) -> float:
        return float(getattr(self._get, "clock_offset", 0.0))

    def measure_clock(self) -> bool:
        """Three small answers, so that the difference between the clocks is known. What was measured before may be out of date.
        Says whether the service has answered."""
        if isinstance(self._get, Web):
            self._get.forget_time()
        answers = 0
        for _ in range(3):
            with contextlib.suppress(DataError):
                self.today("RELIANCE")
                answers += 1
        return answers == 3

    def _request(self, url: str, tries: int = 4) -> bytes:
        problem = ""
        for attempt in range(tries):
            if attempt:
                self._sleep(2.0**attempt)
            self.limiter.wait()
            try:
                status, body = self._get(url)
            except OSError as exc:  # network errors of requests are OSErrors
                problem = type(exc).__name__
                continue
            if status == 200:
                return body
            problem = f"HTTP {status}"
            if status not in _AGAIN:
                break
            if status == 429:
                self.limiter.pause(20.0 * (attempt + 1))
        raise DataError(f"the price service did not answer ({problem})")

    def _key(self, symbol: str) -> str:
        with self._keys_lock:
            if self._keys is None:
                body = self._request(INSTRUMENTS)
                try:
                    rows = json.loads(gzip.decompress(body) if body[:2] == b"\x1f\x8b" else body)
                    self._keys = {
                        str(r["trading_symbol"]): str(r["instrument_key"])
                        for r in rows
                        if r.get("segment") == "NSE_EQ" and r.get("instrument_type") == "EQ"
                    }
                except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
                    raise DataError(f"the list of stocks is not readable ({type(exc).__name__})") from None
        if symbol not in self._keys:
            raise DataError(f"{symbol} is not in the service's list of NSE shares")
        return quote(self._keys[symbol], safe="")

    def _candles(self, url: str, symbol: str, minutes: int, tries: int = 4) -> Raw:
        body = self._request(url, tries)
        try:
            answer = json.loads(body)
            if answer.get("status") != "success":
                raise DataError(f"{symbol}: the price service answered with an error")
            return _parse(answer["data"]["candles"], symbol, minutes)
        except (ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
            raise DataError(f"{symbol}: the answer is not readable ({type(exc).__name__})") from None

    def history(self, symbol: str, first: date, last: date, minutes: int) -> tuple[Raw, Pieces]:
        """Finished days. Asked in four-week pieces from the end backwards. A piece without prices is only believable before
        the first trading day of the stock, so nothing older may follow it. Therefore every piece is asked for, empty or not."""
        key, first = self._key(symbol), max(first, FIRST_DAY)
        parts: list[Raw] = []
        asked = blank = 0
        b = last
        while b >= first:
            a = max(b - timedelta(days=PIECE_DAYS - 1), first)
            if parts and (b - a).days < 7 and a == first:  # a short last piece may hold no session at all
                a = max(a - timedelta(days=7), FIRST_DAY)
            got = self._candles(f"{API}/{key}/minutes/{minutes}/{b}/{a}", symbol, minutes)
            asked += 1
            got = got.between(first, b)
            if len(got):
                if blank:
                    raise DataError(f"{symbol}: the service left out prices between {b} and {b + timedelta(days=PIECE_DAYS)}")
                parts.append(got)
            else:
                blank += 1
            b = max(b - timedelta(days=PIECE_DAYS - 1), first) - timedelta(days=1)
        if not parts:
            return empty(symbol, minutes), Pieces(asked, blank)
        parts.reverse()
        whole = Raw(symbol, minutes, np.concatenate([p.start for p in parts]),
                    *(np.concatenate([p.column(c) for p in parts]) for c in ("open", "high", "low", "close", "volume")))  # fmt: skip
        return whole, Pieces(asked, blank)

    def today(self, symbol: str, minutes: int = 1) -> Raw:
        """Bars of the running day, the newest one possibly unfinished. One try: the caller asks again soon anyway."""
        return self._candles(f"{API}/intraday/{self._key(symbol)}/minutes/{minutes}", symbol, minutes, tries=1)


def _parse(candles: list[list[Any]], symbol: str, minutes: int) -> Raw:
    if not candles:
        return empty(symbol, minutes)
    start = np.empty(len(candles), np.int64)
    for i, row in enumerate(candles):
        t = datetime.fromisoformat(str(row[0]))
        if t.utcoffset() != timedelta(hours=5, minutes=30) or t.second or t.microsecond:
            raise DataError(f"{symbol}: unexpected time {row[0]!r}")
        start[i] = (t.toordinal() - EPOCH) * 1440 + t.hour * 60 + t.minute
    if any(isinstance(x, (str, bool)) or x is None for row in candles for x in row[1:6]):
        raise DataError(f"{symbol}: a price is not a number")
    values = np.array([row[1:6] for row in candles], dtype=np.float64)
    if not np.isfinite(values).all() or (values[:, :4] <= 0).any() or (values[:, 4] < 0).any():
        raise DataError(f"{symbol}: the service sent a price or volume that cannot be")
    order = np.argsort(start, kind="stable")
    start, values = start[order], values[order]
    if np.any(np.diff(start) == 0):
        raise DataError(f"{symbol}: the same bar came twice")
    return Raw(symbol, minutes, start, *values.T)


__all__ = ["API", "INSTRUMENTS", "Limiter", "Upstox", "Web"]
