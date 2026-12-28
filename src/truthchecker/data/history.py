"""Downloaded prices on this PC: one file per stock and bar length, exactly as the price service gave them.

Every refresh downloads the last saved days once more and compares. If they differ, the service has rewritten its history,
as after a split, and the stock is downloaded again from the start. Old files are kept.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

from truthchecker.core.errors import DataError
from truthchecker.core.sessions import BAR_MIN, Calendar
from truthchecker.core.universe import check_symbol
from truthchecker.data.raw import PRICES, Raw, joined, read_raw, write_raw
from truthchecker.records.files import check_space, read_bytes, write_whole

OVERLAP = 5  # sessions downloaded again at every refresh
MAY_MISS = 3  # sessions of one stock that may be absent, for example during a suspension
ASK_AGAIN = 3  # how often a session without prices, or with too few bars, is asked for again at later refreshes

Outcome = Literal["new", "added", "unchanged", "rewritten"]


@dataclass(frozen=True)
class Pieces:
    """How a download went."""

    asked: int
    empty: int


class Source(Protocol):
    name: str

    def history(self, symbol: str, first: date, last: date, minutes: int) -> tuple[Raw, Pieces]: ...


class History:
    def __init__(self, root: Path, calendar: Calendar, now: Callable[[], datetime] | None = None):
        self.root, self.calendar = root, calendar
        self._now = now or (lambda: datetime.now(UTC))

    def path(self, symbol: str, minutes: int) -> Path:
        return self.root / f"{check_symbol(symbol).replace('&', '_')}_{minutes}m.parquet"

    def have(self, symbol: str, minutes: int) -> Raw | None:
        """None if nothing was saved. A damaged file raises DataError and stays where it is."""
        p = self.path(symbol, minutes)
        return read_raw(p, symbol, minutes) if p.exists() else None

    def about(self, symbol: str, minutes: int) -> dict[str, Any]:
        p = self.path(symbol, minutes).with_suffix(".json")
        if not p.exists():
            return {}
        try:
            d = json.loads(read_bytes(p))
        except ValueError:
            return {"note": "description damaged"}
        return dict(d) if isinstance(d, dict) else {}

    def refresh(self, source: Source, symbol: str, minutes: int, first: date, last: date) -> Outcome:
        """Bring one stock up to date. On any problem the old file stays and DataError tells what was wrong. A damaged file is put
        aside and downloaded again."""
        check_space(self.root)
        last = max((d for d in self.calendar.full_days(max(first, self.calendar.covers[0]), last)), default=last)
        try:
            old = self.have(symbol, minutes)
        except DataError:
            self._put_aside(symbol, minutes)
            old = None
        about = self.about(symbol, minutes)
        if old is None or not len(old) or about.get("source", source.name) != source.name:
            raw, pieces = source.history(symbol, first, last, minutes)
            if old is not None and len(old):
                self._put_aside(symbol, minutes)
            self._save(raw, source, first, last, pieces, "new", {})
            return "new"
        old, about, early = self._ask_for_the_start(source, old, about, first)
        old, about, filled = self._fill_holes(source, old, about)
        filled += early
        newest = date.fromordinal(int(old.day[-1]))
        if newest >= last:
            if filled:
                self._save(old, source, first, last, Pieces(filled, 0), "holes asked again", about)
            return "added" if filled else "unchanged"
        again = [date.fromordinal(int(o)) for o in np.unique(old.day)][-OVERLAP:][0]
        fresh, pieces = source.history(symbol, again, last, minutes)
        if same(old.between(again, newest), fresh.between(again, newest)):
            keep = old.take(old.day < again.toordinal())
            self._save(joined(keep, fresh), source, first, last, pieces, "added", about)
            return "added"
        raw, pieces = source.history(symbol, first, last, minutes)
        self._put_aside(symbol, minutes)
        self._save(raw, source, first, last, pieces, "rewritten", about)
        return "rewritten"

    def _ask_for_the_start(
        self, source: Source, old: Raw, about: Mapping[str, Any], first: date
    ) -> tuple[Raw, dict[str, Any], int]:
        """The file may begin later than wanted, because less was asked for before or the service had nothing for the first months.
        Ask for the part before it. A share that was listed later has none, which is accepted after a few tries."""
        begins = date.fromordinal(int(old.day[0]))
        wanted = self.calendar.full_days(max(first, self.calendar.covers[0]), begins)
        tries = dict(about.get("asked_again", {}))
        key = f"before {begins}"
        if len(wanted) <= 1 or tries.get(key, 0) >= ASK_AGAIN:
            return old, dict(about), 0
        got, _ = source.history(old.symbol, wanted[0], wanted[-2], old.minutes)
        tries[key] = tries.get(key, 0) + 1
        return joined(got, old) if len(got) else old, {**about, "asked_again": tries}, 1

    def _fill_holes(self, source: Source, old: Raw, about: Mapping[str, Any]) -> tuple[Raw, dict[str, Any], int]:
        """Ask again for sessions that had no prices or too few bars. After a few tries the hole is accepted."""
        tries = dict(about.get("asked_again", {}))
        asked = 0
        for text in [*about.get("absent", []), *about.get("short", [])]:
            if tries.get(text, 0) >= ASK_AGAIN:
                continue
            d = date.fromisoformat(text)
            got, _ = source.history(old.symbol, d, d, old.minutes)
            tries[text] = tries.get(text, 0) + 1
            asked += 1
            if len(got) > len(old.between(d, d)):
                before, after = old.take(old.day < d.toordinal()), old.take(old.day > d.toordinal())
                old = joined(joined(before, got), after)
        return old, {**about, "asked_again": tries}, asked

    def _short(self, raw: Raw) -> list[str]:
        """Sessions of which less than nine tenths of the bars are there."""
        days, counts = np.unique(raw.day, return_counts=True)
        out = []
        for o, n in zip(days.tolist(), counts.tolist(), strict=True):
            d = date.fromordinal(o)
            should = sum(role == "trade" for role in self.calendar.minutes(d).values()) * BAR_MIN / raw.minutes
            if n < 0.9 * should:
                out.append(d.isoformat())
        return out

    def _save(
        self, raw: Raw, source: Source, first: date, last: date, pieces: Pieces, how: str, about: Mapping[str, Any]
    ) -> None:
        if not len(raw):
            raise DataError(f"{raw.symbol}: no prices came")
        begin = date.fromordinal(int(raw.day[0]))
        got = set(np.unique(raw.day).tolist())
        absent = [d for d in self.calendar.full_days(begin, last) if d.toordinal() not in got]
        if len(absent) > MAY_MISS:
            raise DataError(f"{raw.symbol}: {len(absent)} trading days are missing in the download, the first is {absent[0]}")
        at = self._now().isoformat(timespec="seconds")
        note = {
            "symbol": raw.symbol, "minutes": raw.minutes, "source": source.name, "asked_from": first.isoformat(),
            "asked_to": last.isoformat(), "first": begin.isoformat(), "last": date.fromordinal(int(raw.day[-1])).isoformat(),
            "rows": len(raw), "absent": [d.isoformat() for d in absent], "short": self._short(raw), "content_sha256": raw.fingerprint(),
            "asked_again": about.get("asked_again", {}),
            "downloads": [*about.get("downloads", []), {"at": at, "how": how, "pieces": pieces.asked, "empty": pieces.empty}][-50:],
        }  # fmt: skip
        write_raw(self.path(raw.symbol, raw.minutes), raw)
        write_whole(self.path(raw.symbol, raw.minutes).with_suffix(".json"), json.dumps(note, indent=1).encode())

    def _put_aside(self, symbol: str, minutes: int) -> None:
        p = self.path(symbol, minutes)
        folder = self.root / "replaced"
        folder.mkdir(exist_ok=True)
        target = folder / f"{p.stem}_until_{self._now():%Y%m%d_%H%M%S}{p.suffix}"
        shutil.copy2(p, target)

    def adopt(self, folder: Path) -> list[str]:
        """Copy the five-minute files of the first version of this program, which came from the same service. Its folder is only
        read. Files that are here already stay."""
        taken = []
        for p in sorted(folder.glob("*_5m.parquet")):
            try:
                old = json.loads(p.with_suffix(".json").read_text())
                symbol = check_symbol(str(old["symbol"]))
            except (OSError, ValueError, KeyError, TypeError):
                continue
            if self.path(symbol, 5).exists() or "asked_from" not in old:  # only complete answers of the service have this mark
                continue
            raw = read_raw(p, symbol, 5)
            note = {
                "symbol": symbol, "minutes": 5, "source": "upstox", "asked_from": old["asked_from"], "rows": len(raw),
                "first": date.fromordinal(int(raw.day[0])).isoformat(), "last": date.fromordinal(int(raw.day[-1])).isoformat(),
                "content_sha256": raw.fingerprint(), "absent": [],
                "downloads": [{"at": str(old.get("fetched_at", "")), "how": "copied from the first version", "pieces": 0, "empty": 0}],
            }  # fmt: skip
            write_raw(self.path(symbol, 5), raw)
            write_whole(self.path(symbol, 5).with_suffix(".json"), json.dumps(note, indent=1).encode())
            taken.append(symbol)
        return taken

    def symbols(self, minutes: int) -> list[str]:
        out = []
        for p in sorted(self.root.glob(f"*_{minutes}m.json")):
            try:
                out.append(check_symbol(str(json.loads(read_bytes(p))["symbol"])))
            except (ValueError, KeyError, TypeError):
                continue
        return out


def same(a: Raw, b: Raw) -> bool:
    return (
        len(a) == len(b)
        and bool(np.array_equal(a.start, b.start))
        and all(np.array_equal(a.column(c), b.column(c)) for c in (*PRICES, "volume"))
    )
