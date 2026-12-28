"""The record of the days with pretend money. Every step is written down before the next one, and nothing is changed afterwards.

day opened    accounts with their rules and settings, costs and limits, stocks, stocks kept out and why
step          one bar: when it was worked out, which stocks came too late, what the accounts did
day closed    result of each account with every trade
checked       the same day worked out again next morning from the corrected prices, and what that changes
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from datetime import date, datetime
from pathlib import Path
from typing import Any

import numpy as np

from truthchecker.core.sessions import SLOTS
from truthchecker.data.raw import Bools
from truthchecker.live.today import Pretend
from truthchecker.records.chain import Chain, Row

NAME = "truthchecker days with pretend money"


def book_name(demo: bool) -> str:
    return NAME + (" on invented prices" if demo else "")


class Days:
    def __init__(self, path: Path, copy: Path | None = None, now: Callable[[], datetime] | None = None, demo: bool = False):
        self.chain = Chain(path, book_name(demo), copy, now)
        self._first: dict[str, int] = {}  # row in which a day was opened; everything about it comes later

    @classmethod
    def look(cls, path: Path, demo: bool = False) -> Days:
        """Only for reading."""
        self = cls.__new__(cls)
        self.chain, self._first = Chain.look(path, book_name(demo)), {}
        return self

    def open(
        self,
        day: date,
        accounts: Sequence[Pretend],
        symbols: Sequence[str],
        blocked: Mapping[str, str],
        software: Mapping[str, str],
        earlier_prices: str = "",
        terms: Mapping[str, Any] | None = None,
    ) -> None:
        """The first opening of a day counts. After a restart the accounts of the morning go on."""
        if self.opened(day) is None:
            rules = [
                {
                    "id": a.id,
                    "title": a.title,
                    "status": a.status,
                    "logic": a.rule.logic,
                    "values": dict(a.values),
                    "text": a.rule.text,
                }
                for a in accounts
            ]
            self.chain.append(
                "day opened",
                {
                    "day": day.isoformat(),
                    "accounts": rules,
                    "stocks": list(symbols),
                    "blocked": dict(blocked),
                    "software": dict(software),
                    "earlier_prices": earlier_prices,
                    "terms": dict(terms or {}),
                },
            )

    def step(
        self, day: date, bar: int, seconds: float, late: Sequence[str], events: Mapping[str, Sequence[Mapping[str, Any]]]
    ) -> None:
        self.chain.append("step", {"day": day.isoformat(), "bar": bar, "seconds": round(seconds, 1), "late": list(late),
                                   "events": {k: list(v) for k, v in events.items() if v}})  # fmt: skip

    def close(self, day: date, accounts: Sequence[Mapping[str, Any]], note: str = "") -> None:
        if self.closed(day) is None:
            steps = self.steps(day)
            seen = sum(1 for r in steps if len(r.body["late"]) == 0)
            self.chain.append(
                "day closed",
                {
                    "day": day.isoformat(),
                    "accounts": list(accounts),
                    "bars_worked_out": len(steps),
                    "bars_complete": seen,
                    "note": note,
                },
            )

    def checked(self, day: date, differences: Mapping[str, Any]) -> None:
        self.chain.append("checked", {"day": day.isoformat(), **differences})

    # --- reading ---------------------------------------------------------------------------------

    def _of(self, kind: str, day: date) -> list[Row]:
        key = day.isoformat()
        if key not in self._first:
            opened = next((r for r in self.chain.rows("day opened") if r.body["day"] == key), None)
            if opened is None:
                return []
            self._first[key] = opened.n
        return [r for r in self.chain.rows(kind, since=self._first[key]) if r.body["day"] == key]

    def opened(self, day: date) -> Row | None:
        return next(iter(self._of("day opened", day)), None)

    def closed(self, day: date) -> Row | None:
        return next(iter(self._of("day closed", day)), None)

    def was_checked(self, day: date) -> bool:
        return bool(self._of("checked", day))

    def steps(self, day: date) -> list[Row]:
        return self._of("step", day)

    def presence(self, day: date, symbols: Sequence[str], slow: float) -> tuple[Bools, Bools]:
        """(stock, bar) known in time, and (bar) during which the program was not running."""
        in_time = np.zeros((len(symbols), SLOTS), bool)
        off = np.ones(SLOTS, bool)
        for r in self.steps(day):
            b = int(r.body["bar"])
            off[b] = False
            if r.body["seconds"] <= slow:
                late = set(r.body["late"])
                in_time[:, b] = [s not in late for s in symbols]
        return in_time, off

    def known(self, day: date) -> dict[str, list[dict[str, Any]]]:
        """Everything that is on record about the accounts on a day, in order."""
        out: dict[str, list[dict[str, Any]]] = {}
        for r in self.steps(day):
            for k, v in r.body["events"].items():
                out.setdefault(k, []).extend(v)
        return out

    def closings(self) -> dict[date, Row]:
        """The result row of every finished day."""
        return {date.fromisoformat(r.body["day"]): r for r in self.chain.rows("day closed")}

    def openings(self) -> dict[date, Row]:
        return {date.fromisoformat(r.body["day"]): r for r in self.chain.rows("day opened")}

    def days(self) -> list[date]:
        return [date.fromisoformat(r.body["day"]) for r in self.chain.rows("day opened")]


__all__ = ["NAME", "Days", "book_name"]
