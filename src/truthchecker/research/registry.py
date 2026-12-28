"""The record of everything ever tried. It is written before an experiment starts and again when it is done, never changed.

Kinds of rows
    periods           which days are for development, which are locked, and from when on days count as future
    plan              what is going to be tried: strategy text, every setting, dataset, costs, versions
    result            daily results of every setting, evidence, verdict, fingerprints of the files with the trades
    failed            a run that ended with an error; its settings still count as tried
    looked            other cuts of the results that were shown, such as market conditions; they count as tries too
    together          several rules in one account; one more try
    holdout opened    the one opening: which rules, on which data
    holdout result    what came out
    seen on holdout   strategies whose results on the holdout days were known before the lock existed, and how many tries of
                      that time have no daily results here
    tried elsewhere   how many settings were tried in other folders of this PC; they count here too
    forward planned, forward result, repeated
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from truthchecker.core.errors import HoldoutLocked, RegistryBroken, TruthError
from truthchecker.core.hashing import digest
from truthchecker.data.dataset import Plan
from truthchecker.data.raw import Floats
from truthchecker.evidence.blocks import usable
from truthchecker.records.chain import Chain, Row, read_copy
from truthchecker.research.thresholds import Thresholds

REAL, DEMO = "truthchecker experiments", "truthchecker experiments on invented prices"
_Known = tuple[dict[str, str], dict[tuple[str, str], tuple[str, Floats | None]]]


@dataclass(frozen=True)
class Tried:
    """Everything tried on the same sessions, apart from one group of settings."""

    series: Floats  # sessions x settings with a usable daily result
    ids: tuple[str, ...]
    by_number: int  # settings without one: lost, failed, too few trades, or other sessions

    @property
    def count(self) -> int:
        return len(self.ids) + self.by_number


class Registry:
    def __init__(self, path: Path, copy: Path | None = None, demo: bool = False, now: Callable[[], datetime] | None = None):
        self.demo = demo
        self._copy = copy
        self._last_settings: tuple[tuple[str, str | None], _Known] | None = None
        self.chain = Chain(path, DEMO if demo else REAL, copy, now, self._about)

    @classmethod
    def look(cls, path: Path, demo: bool = False, copy: Path | None = None) -> Registry:
        """Only for reading. `copy` is where its second copy lies, to find the other records on this PC."""
        self = cls.__new__(cls)
        self.demo, self.chain, self._last_settings = demo, Chain.look(path, DEMO if demo else REAL), None
        self._copy = copy
        return self

    # --- other records on this PC ----------------------------------------------------------------

    def _about(self) -> dict[str, Any]:
        """What other records have to know of this one: how much was tried here, which days are locked, and in which years a forward
        test was planned."""
        chain: Chain | None = getattr(self, "chain", None)
        if chain is None:  # the first row is just being written
            return {"tries": 0, "locked": None, "forward": []}
        periods, planned = chain.rows("periods"), chain.rows("forward planned")
        return {"tries": self.number_of_tries(), "locked": periods[0].body["holdout"] if periods else None,
                "forward": sorted({r.body["planned_on"][:4] for r in planned})}  # fmt: skip

    def others(self) -> list[dict[str, Any]]:
        """Records of the same kind in other folders of this PC, as their second copies tell. Another folder is no fresh start."""
        mine = self._copy
        if mine is None or not mine.parent.exists():
            return []
        same_kind = sorted(mine.parent.glob(f"{mine.stem.rsplit('_', 1)[0]}_*.json"))
        found = [{**read_copy(p), "id": p.stem} for p in same_kind if p != mine]
        # Of a copy that cannot be read nobody knows what it would say, so it is taken for the worst.
        worst = {"path": "a folder whose second copy is damaged", "counts": {"holdout opened": 1}, "damaged": True}
        return [
            o if "name" in o else {**worst, "id": o["id"]} for o in found if o.get("name", self.chain.name) == self.chain.name
        ]

    def note_others(self) -> None:
        """What was tried in other folders counts here too."""
        known = {r.body["id"]: r.body["tries"] for r in self.chain.rows("tried elsewhere")}
        for o in self.others():
            if int(o.get("tries", 0)) > known.get(o["id"], 0):
                self.chain.append("tried elsewhere", {"id": o["id"], "path": o.get("path", ""), "tries": int(o["tries"])})

    def tries_elsewhere(self) -> int:
        newest = {r.body["id"]: int(r.body["tries"]) for r in self.chain.rows("tried elsewhere")}
        return sum(newest.values())

    def opened_elsewhere(self) -> str | None:
        """The folder of another record on this PC in which the same locked days were opened."""
        periods = self.chain.rows("periods")
        mine = periods[0].body["holdout"] if periods else None
        for o in self.others():
            theirs = o.get("locked")
            same = mine is None or theirs is None or (theirs[0] <= mine[1] and mine[0] <= theirs[1])
            if o.get("counts", {}).get("holdout opened") and same:
                return str(o.get("path") or "another folder")
        return None

    def planned_elsewhere(self, year: int) -> str | None:
        """The folder of another record on this PC that has used the forward test of this year."""
        return next(
            (
                str(o.get("path") or "another folder")
                for o in self.others()
                if str(year) in o.get("forward", []) or o.get("damaged")
            ),
            None,
        )

    # --- what was tried --------------------------------------------------------------------------

    def _settings(self, calendar: str | None = None) -> _Known:
        """Every setting ever tried: its number and what it was, and (what it was, what came out) with its newest number and its daily
        result, if there is one on these sessions. The same setting with the very same result is one try, also if a later version of
        the program numbered it anew."""
        key = (self.chain.head()[1], calendar)
        if self._last_settings is None or self._last_settings[0] != key:
            what: dict[str, str] = {}
            for p in self.chain.rows("plan"):
                logic = p.body.get("strategy", {}).get("logic", "")
                what.update({v["id"]: digest([logic, v["values"]]) for v in p.body["variants"]})
            series: dict[str, list[int]] = {}
            here: dict[str, bool] = {}  # whether the result is about these sessions
            for r in self.chain.rows("result", "looked", "together"):
                if r.kind != "result":
                    what.update({k: k for k in r.body["series"]})
                series.update(r.body["series"])
                here.update(dict.fromkeys(r.body["series"], calendar is None or r.body["calendar"] == calendar))
            out: dict[tuple[str, str], tuple[str, Floats | None]] = {}
            for k, same in what.items():
                x = series.get(k)
                usable_ = x is not None and here[k]
                out[same, "" if x is None else digest(x)] = (k, np.asarray(x, dtype=np.float64) / 1e7 if usable_ else None)
            self._last_settings = key, (what, out)
        return self._last_settings[1]

    def number_of_tries(self) -> int:
        """Everything ever tried here, without what was tried in other folders."""
        return len(self._settings()[1]) + self._lost()

    def _lost(self) -> int:
        return sum(int(r.body["tries_without_results"]) for r in self.chain.rows("seen on holdout"))

    def tried(self, calendar: str, th: Thresholds, without: Mapping[str, Sequence[int]] | None = None) -> Tried:
        """All settings on record. `calendar` names the sessions they must be about, `without` the settings that are left out, each with
        its daily result."""
        what, known = self._settings(calendar)
        out = without or {}
        gone = {(what[k], digest(list(x))) for k, x in out.items() if k in what}
        others = {k: x for pair, (k, x) in known.items() if k not in out and pair not in gone}
        good = {k: x for k, x in others.items() if x is not None and usable(
            x, x != 0, th.test.block_days, th.sample.active_days, th.sample.active_blocks_share)}  # fmt: skip
        table = np.column_stack(list(good.values())) if good else np.zeros((0, 0))
        return Tried(table, tuple(good), len(others) - len(good) + self._lost() + self.tries_elsewhere())

    # --- writing ---------------------------------------------------------------------------------

    def same_periods(self, plan: Plan) -> None:
        """Which days are for development and which are locked is on record once. A dataset cut differently is refused, or the locked
        days could be tested as if they were ordinary ones."""
        now = {k: [d.isoformat() for d in getattr(plan, k)] for k in ("development", "holdout")}
        now["forward_from"] = [plan.forward_from.isoformat()]
        rows = self.chain.rows("periods")
        if not rows:
            self.chain.append("periods", now)
        elif rows[0].body != now:
            raise HoldoutLocked("the days of this dataset are divided differently from what is on record, so it cannot be used")
        for o in self.others():
            if o.get("locked") and o["locked"] != now["holdout"]:
                raise HoldoutLocked(
                    f"the program in {o.get('path')} has locked other days, {' to '.join(o['locked'])}; both must lock the same"
                )

    def plan(self, experiment: str, body: Mapping[str, Any]) -> Row:
        """A second plan for a run that never finished would count its settings once more, so the first one is used again."""
        open_plan = self.plan_of(experiment)
        if open_plan is not None and self.result_of(experiment) is None:
            return open_plan
        return self.chain.append("plan", {"experiment": experiment, **body})

    def result(self, experiment: str, body: Mapping[str, Any]) -> Row:
        if self.plan_of(experiment) is None:
            raise RegistryBroken("a result without a plan is not accepted")
        return self.chain.append("result", {"experiment": experiment, **body})

    def failed(self, experiment: str, error: str) -> Row:
        return self.chain.append("failed", {"experiment": experiment, "error": error[:2000]})

    # --- reading ---------------------------------------------------------------------------------

    def _last(self, kind: str, experiment: str) -> Row | None:
        found = [r for r in self.chain.rows(kind) if r.body["experiment"] == experiment]
        return found[-1] if found else None

    def plan_of(self, experiment: str) -> Row | None:
        return self._last("plan", experiment)

    def result_of(self, experiment: str) -> Row | None:
        return self._last("result", experiment)

    def experiments(self) -> list[dict[str, Any]]:
        """One entry per experiment, newest first, with its state."""
        done = {r.body["experiment"]: r for r in self.chain.rows("result")}
        broken = {r.body["experiment"]: r for r in self.chain.rows("failed")}
        out, seen = [], set()
        for r in reversed(self.chain.rows("plan")):
            e = r.body["experiment"]
            if e in seen:
                continue
            seen.add(e)
            res = done.get(e)
            state = "done" if res else "failed" if e in broken else "not finished"
            out.append(
                {
                    "experiment": e,
                    "plan": r,
                    "result": res,
                    "state": state,
                    "error": broken[e].body["error"] if e in broken else None,
                }
            )
        return out

    def results_of_strategy(self, strategy: str) -> list[Row]:
        """Newest result of every experiment with this strategy."""
        newest = {r.body["experiment"]: r for r in self.chain.rows("result") if r.body["strategy"]["id"] == strategy}
        return list(newest.values())

    # --- the holdout -----------------------------------------------------------------------------

    def seen(self) -> set[str]:
        """Strategies whose results on the locked days were known before the lock existed."""
        return {name for r in self.chain.rows("seen on holdout") for name in r.body["strategies"]}

    def mark_seen(self, strategies: Sequence[str], tries_without_results: int, why: str) -> None:
        """Once, when the record is started."""
        if not self.chain.rows("seen on holdout"):
            body = {"strategies": sorted(strategies), "tries_without_results": tries_without_results, "why": why}
            self.chain.append("seen on holdout", body)

    def opening(self) -> Row | None:
        rows = self.chain.rows("holdout opened")
        return rows[-1] if rows else None

    def open_holdout(self, body: Mapping[str, Any]) -> Row:
        if self.opening() is not None:
            raise HoldoutLocked(
                "the holdout was opened before. It is spent: new rules can only prove themselves on future sessions."
            )
        if (other := self.opened_elsewhere()) is not None:
            raise HoldoutLocked(
                f"the holdout was opened before, by the program in {other}. It is spent for every folder on this PC."
            )
        self._others_must_learn()
        return self.chain.append("holdout opened", body)

    def _others_must_learn(self) -> None:
        """Before something is used up for all folders on this PC, the place where they look for it must work."""
        if why := self.chain.renew_copy():
            raise HoldoutLocked(f"nothing was used up, because {why}")

    def plan_ahead(self, body: Mapping[str, Any]) -> Row:
        self._others_must_learn()
        return self.chain.append("forward planned", body)

    def close(self) -> None:
        self.chain.close()


def stored(x: Floats) -> list[int]:
    """Daily results as whole numbers: ten-millionths of the capital, which is 5 paise of Rs 5,00,000. The evidence is worked out
    from these numbers, so that it can be worked out again from the record alone."""
    if not np.isfinite(x).all():
        raise TruthError("a daily result is not a number")
    return [int(v) for v in np.round(x * 1e7)]


class Opening:
    """Lets exactly the dataset named in the opening through, and only while its result is missing."""

    def __init__(self, registry: Registry, row: Row):
        self._registry, self._row = registry, row

    def admit(self, dataset_id: str) -> None:
        now = self._registry.opening()
        if now is None or now.n != self._row.n or now.hash != self._row.hash:
            raise HoldoutLocked("this opening is not on record")
        if now.body["dataset"] != dataset_id:
            raise HoldoutLocked(f"the holdout was opened for dataset {now.body['dataset']}, not for {dataset_id}")
        if self._registry.chain.rows("holdout result"):
            raise HoldoutLocked("the holdout was opened and its result is on record; it is not opened again")


__all__ = ["DEMO", "REAL", "Opening", "Registry", "Tried", "stored"]
