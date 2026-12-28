"""Fixed datasets. A dataset is named by a hash of its contents, never changes, and carries everything needed to read it.

Development, holdout and later days are kept in separate files. The loader hands out holdout days only when a gate, held by
the record of experiments, allows it for this very dataset and purpose.
"""

from __future__ import annotations

import io
import json
import shutil
import zipfile
import zlib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

from truthchecker.core.actions import Actions, load_actions
from truthchecker.core.errors import ConfigError, DataError, HoldoutLocked
from truthchecker.core.hashing import digest, digest_arrays, digest_text
from truthchecker.core.sessions import SLOTS, load_calendar
from truthchecker.core.settings import Clock, build, read_yaml
from truthchecker.core.ticks import load_ticks
from truthchecker.core.universe import load_universe
from truthchecker.data import checks
from truthchecker.data.raw import PRICES, Floats, Raw
from truthchecker.data.tables import PER_STOCK, Late, Problem, Tables, build_tables, five_from_one
from truthchecker.records.files import check_space, read_bytes, write_folder

SCHEMA = 2
FACTS = ("late_prices", "first", "last", "sessions", "industries", "left_out", "coverage", "stock_list_status", "problems",
         "findings_on_later_days")  # fmt: skip
TABLE_FILES = ("calendar.yaml", "stocks.yaml", "corporate_actions.yaml", "ticks.yaml")
PARTS = ("development", "holdout", "forward")
LOOK_BACK = 45  # sessions before the locked days that the checks of trading levels need


@dataclass(frozen=True)
class Account:
    """The money every rule is tested with. It starts each morning with the same amount."""

    capital: float
    per_stock_pct: float
    per_industry_pct: float
    per_side_pct: float
    max_positions: int
    max_trades_per_day: int
    daily_loss_pct: float
    service_orders: int
    risk_per_trade_pct: float | None = None  # if set, fewer shares so that a stop costs at most this, and no trade without a stop

    def __post_init__(self) -> None:
        if not 0 < self.per_stock_pct <= self.per_industry_pct <= 100 or not 0 < self.per_side_pct <= 100:
            raise ConfigError("limits must satisfy 0 < per stock <= per industry <= 100 and 0 < per side <= 100")
        if self.capital <= 0 or self.max_positions < 1 or self.max_trades_per_day < 1 or self.daily_loss_pct <= 0:
            raise ConfigError("capital, positions, trades and loss limit must be positive")
        if self.risk_per_trade_pct is not None and not 0 < self.risk_per_trade_pct <= 100:
            raise ConfigError("risk_per_trade_pct must be above 0 and at most 100")
        if not 1 <= self.service_orders <= 25:
            raise ConfigError("service_orders must be between 1 and 25")


@dataclass(frozen=True)
class Plan:
    """config/research.yaml: which days may be used for what, and the account."""

    schema: int
    fixed_on: date
    development: tuple[date, date]
    warm_up_sessions: int
    holdout: tuple[date, date]
    forward_from: date
    account: Account
    square_off: Clock
    seed: int

    def __post_init__(self) -> None:
        a, b = self.development, self.holdout
        if not a[0] < a[1] < b[0] < b[1] < self.forward_from or self.schema != 1:
            raise ConfigError("development, holdout and forward days must follow each other")

    def part(self, day: date) -> str | None:
        for name, (a, b) in (("development", self.development), ("holdout", self.holdout)):
            if a <= day <= b:
                return name
        return "forward" if day >= self.forward_from else None


def load_plan(path: Path) -> Plan:
    return build(Plan, read_yaml(path), path.name)


class Gate(Protocol):
    """Decides who may see holdout days. Must leave a trace before it lets anybody through."""

    def admit(self, dataset_id: str) -> None: ...


class Locked:
    """The gate used when nobody asked for the holdout."""

    def admit(self, dataset_id: str) -> None:
        raise HoldoutLocked("these days are locked; they are opened once, on purpose, through the record of experiments")


@dataclass(frozen=True)
class Dataset:
    id: str
    manifest: Mapping[str, Any]
    tables: Tables
    plan: Plan

    @property
    def problems(self) -> list[Problem]:
        return [Problem(**{**p, "days": tuple(date.fromisoformat(d) for d in p["days"])}) for p in self.manifest["problems"]]


def _pack(t: Tables) -> dict[str, np.ndarray]:
    def paise(x: Floats) -> np.ndarray:
        return np.where(np.isfinite(x), np.round(x * 100), -1).astype(np.int32)

    out = {
        "days": t.ordinals.astype(np.int32),
        **{k: paise(getattr(t, k)) for k in (*PRICES, "before", "tick", "step")},
        "volume": np.where(np.isfinite(t.volume), t.volume, -1).astype(np.int64),
        "fault": t.fault.astype(np.int16),
        "footing": t.footing.astype(np.float64),
        "member": t.member.astype(np.uint8),
        "trading": t.trading.astype(np.uint8),
    }
    if t.late:
        out |= {"late_open": paise(t.late.open), "late_high": paise(t.late.high), "late_low": paise(t.late.low)}
    return out


def _unpack(z: Mapping[str, np.ndarray], symbols: tuple[str, ...], industry: tuple[str, ...]) -> Tables:
    def rupees(k: str) -> Floats:
        x = z[k]
        return np.where(x >= 0, x / 100.0, np.nan)

    v = z["volume"]
    late = Late(rupees("late_open"), rupees("late_high"), rupees("late_low")) if "late_open" in z else None
    return Tables(
        days=tuple(date.fromordinal(int(o)) for o in z["days"]),
        symbols=symbols,
        industry=industry,
        open=rupees("open"),
        high=rupees("high"),
        low=rupees("low"),
        close=rupees("close"),
        volume=np.where(v >= 0, v.astype(np.float64), np.nan),
        fault=z["fault"].astype(np.int64),
        before=rupees("before"),
        footing=z["footing"].astype(np.float64),
        member=z["member"].astype(bool),
        tick=rupees("tick"),
        step=rupees("step"),
        trading=z["trading"].astype(bool),
        late=late,
    )


def join(parts: list[Tables]) -> Tables:
    """Periods one after the other."""
    if len(parts) == 1:
        return parts[0]

    late = None
    if all(p.late for p in parts):
        late = Late(*(np.concatenate([getattr(p.late, k) for p in parts], axis=1) for k in ("open", "high", "low")))
    joined: dict[str, Any] = {k: np.concatenate([getattr(p, k) for p in parts], axis=1) for k in PER_STOCK}
    joined |= {
        "days": tuple(d for p in parts for d in p.days),
        "trading": np.concatenate([p.trading for p in parts]),
        "late": late,
    }
    return replace(parts[0], **joined)


class Datasets:
    def __init__(self, root: Path):
        self.root = root

    # --- making ----------------------------------------------------------------------------------

    def freeze(self, raws: Mapping[str, Raw], config: Path, about: Mapping[str, Mapping[str, Any]], last: date) -> str:
        """Make a dataset from downloaded bars. `about` says for each stock where its bars came from and when. Stocks that
        fail a check are left out and named, never quietly. Returns the id; the same contents give the same id."""
        check_space(self.root)
        plan = load_plan(config / "research.yaml")
        calendar, universe = load_calendar(config / "calendar.yaml"), load_universe(config / "stocks.yaml")
        actions, ticks = load_actions(config / "corporate_actions.yaml"), load_ticks(config / "ticks.yaml")
        first = plan.development[0]
        problems: list[Problem] = []
        five: dict[str, Raw] = {}
        late: dict[str, dict[str, Floats]] = {}
        for sym in sorted(raws):
            raw = raws[sym].between(first, last)
            known = raw.between(first, plan.development[1])
            found = checks.check_rows(known, calendar) + checks.check_actions(raw, actions)
            if not len(known):
                found.append(Problem("B3", "block", sym, "no prices at all"))
            problems += found
            if any(p.level == "block" for p in found):
                continue
            if raw.minutes == 1:
                five[sym], late[sym] = five_from_one(raw)
            else:
                five[sym] = raw
        if not five:
            raise DataError("no stock passed the checks")
        everywhere = len(late) == len(five)
        t = build_tables(five, calendar, universe, actions, ticks, first, last, late if everywhere else None)
        ends = sum(d <= plan.development[1] for d in t.days)
        open_days = t.span(0, ends)
        found = checks.check_history(open_days, actions) + checks.check_days(open_days)
        problems += found
        out = {p.symbol for p in found if p.level == "block"}
        good = tuple(s for s in t.symbols if s not in out)
        if not good:
            raise DataError("no stock passed the checks")
        t, locked = _later(t.only(good), actions, ends)
        parts = {name: [j for j, d in enumerate(t.days) if plan.part(d) == name] for name in PARTS}
        packed = {name: _pack(t.span(j[0], j[-1] + 1)) for name, j in parts.items() if j}
        if "holdout" in packed:  # what was found on locked days is locked too
            text = json.dumps([_plain(p) for p in locked], ensure_ascii=False).encode()
            packed["holdout"]["findings"] = np.frombuffer(text, dtype=np.uint8)
        tables = {f: digest_text(config / f) for f in TABLE_FILES}
        facts = {
            "late_prices": everywhere,
            "first": t.days[0].isoformat(),
            "last": t.days[-1].isoformat(),
            "sessions": {name: len(j) for name, j in parts.items()},
            "industries": {s: universe.industry(s) for s in good},
            "left_out": {s: next(p.what for p in problems if p.symbol == s and p.level == "block") for s in sorted(set(raws) - set(good))},
            "coverage": _coverage(t, universe.missing, {d: universe.on(d) for d in t.days}),
            "stock_list_status": universe.status,
            "problems": [_plain(p) for p in problems],
            "findings_on_later_days": len(locked),
        }  # fmt: skip
        contents = {
            "schema": SCHEMA, "rules": checks.RULES_VERSION, "symbols": good, "tables": tables,
            "parts": {name: digest_arrays(p) for name, p in packed.items()}, "plan": digest_text(config / "research.yaml"),
            "facts": digest(facts),
        }  # fmt: skip
        dataset_id = "D" + digest(contents)[:10]
        manifest = {
            "id": dataset_id,
            "contents": contents,
            "made": datetime.now(UTC).isoformat(timespec="seconds"),
            "bar_minutes": 5,
            "stamp": "start of the bar, Asia/Kolkata",
            "prices": "as traded; the provider's adjustments were taken back with corporate_actions.yaml",
            "stocks": {s: {**dict(about.get(s, {})), "bars": len(raws[s]), "content_sha256": raws[s].fingerprint()} for s in good},
            **facts,
        }  # fmt: skip
        folder = self.root / dataset_id
        if folder.exists():
            self.verify(dataset_id)  # already there; make sure it is whole
            return dataset_id

        def fill(tmp: Path) -> None:
            for name, arrays in packed.items():
                buffer = io.BytesIO()
                np.savez_compressed(buffer, allow_pickle=False, **arrays)
                (tmp / f"{name}.npz").write_bytes(buffer.getvalue())
            for f in (*TABLE_FILES, "research.yaml"):
                shutil.copyfile(config / f, tmp / f)
            (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")

        write_folder(folder, fill)
        return dataset_id

    # --- reading ---------------------------------------------------------------------------------

    def all(self) -> list[Mapping[str, Any]]:
        """Manifests, newest first. Damaged ones are listed with an error instead of being hidden."""
        out: list[Mapping[str, Any]] = []
        for p in self.root.glob("D*/manifest.json"):
            try:
                out.append(self.manifest(p.parent.name))
            except DataError as exc:
                out.append({"id": p.parent.name, "made": "", "error": str(exc)})
        return sorted(out, key=lambda m: str(m["made"]), reverse=True)

    def manifest(self, dataset_id: str) -> Mapping[str, Any]:
        path = self.root / dataset_id / "manifest.json"
        if not path.exists():
            raise DataError(f"dataset {dataset_id} is not here")
        try:
            m = json.loads(read_bytes(path))
            named = "D" + digest(m["contents"])[:10]
            facts = digest({k: m[k] for k in FACTS})
        except (ValueError, KeyError, TypeError):
            raise DataError(f"dataset {dataset_id}: the manifest is damaged") from None
        if m["id"] != dataset_id or named != dataset_id or facts != m["contents"]["facts"]:
            raise DataError(f"dataset {dataset_id}: the manifest does not belong to it or was changed")
        result: Mapping[str, Any] = m
        return result

    def load(
        self, dataset_id: str, period: Literal["development", "holdout"] = "development", gate: Gate | None = None
    ) -> Dataset:
        """`holdout` returns the development days as well, because measurements need the days before."""
        if period not in ("development", "holdout"):
            raise DataError(f"there is no period {period!r} to load")
        m = self.manifest(dataset_id)
        folder = self.root / dataset_id
        for f, expected in {**m["contents"]["tables"], "research.yaml": m["contents"]["plan"]}.items():
            if digest_text(folder / f) != expected:
                raise DataError(f"dataset {dataset_id}: {f} was changed")
        wanted = ["development"]
        if period == "holdout":
            (gate or Locked()).admit(dataset_id)
            wanted.append("holdout")
        symbols = tuple(m["contents"]["symbols"])
        industry = tuple(m["industries"][s] for s in symbols)
        arrays = [self._part(m, name) for name in wanted]
        findings = list(m["problems"])
        if period == "holdout":
            findings += json.loads(arrays[-1]["findings"].tobytes())
        tables = join([_unpack(a, symbols, industry) for a in arrays])
        return Dataset(dataset_id, {**m, "problems": findings}, tables, load_plan(folder / "research.yaml"))

    def verify(self, dataset_id: str, needs: str = "development") -> None:
        """Every part is there and unchanged. Shows nothing, so it may be asked before a locked part is opened."""
        m = self.manifest(dataset_id)
        if needs not in m["contents"]["parts"]:
            raise DataError(f"dataset {dataset_id} has no {needs} days")
        for name in m["contents"]["parts"]:
            self._part(m, name)

    def _part(self, m: Mapping[str, Any], name: str) -> dict[str, np.ndarray]:
        """The prices of one period, compared with their fingerprint."""
        dataset_id = str(m["id"])
        if name not in m["contents"]["parts"]:
            raise DataError(f"dataset {dataset_id} has no {name} days")
        try:
            with np.load(io.BytesIO(read_bytes(self.root / dataset_id / f"{name}.npz")), allow_pickle=False) as z:
                arrays = {k: z[k] for k in z.files}
        except (ValueError, OSError, KeyError, EOFError, zipfile.BadZipFile, zlib.error) as exc:
            raise DataError(f"dataset {dataset_id}: {name} prices are damaged ({type(exc).__name__})") from None
        if digest_arrays(arrays) != m["contents"]["parts"][name]:
            raise DataError(f"dataset {dataset_id}: {name} prices were changed")
        return arrays


def _plain(p: Problem) -> dict[str, Any]:
    return {**asdict(p), "days": [d.isoformat() for d in p.days]}


def _later(t: Tables, actions: Actions, ends: int) -> tuple[Tables, list[Problem]]:
    """Checks of the days after the development period. They never reach back: what they find stops trading in the stock from
    that day on, but earlier days stay as they are."""
    if ends >= len(t.days):
        return t, []
    back = max(ends - LOOK_BACK, 0)
    rest = t.span(back, len(t.days))
    found = checks.check_history(rest, actions, since=ends - back) + checks.check_days(rest, since=ends - back)
    fault = t.fault.copy()
    for p in found:
        if p.level == "block":
            fault[t.stock(p.symbol), t.days.index(p.days[0]) :] = 0
    return replace(t, fault=fault), [replace(p, level="stop") if p.level == "block" else p for p in found]


def _coverage(t: Tables, never: Mapping[str, str], members: Mapping[date, list[str]]) -> dict[str, Any]:
    """How much of the historic index is really there. A list of today's winners covers far less than all of it."""
    have = {s: i for i, s in enumerate(t.symbols)}
    wanted = present = 0
    absent: dict[str, int] = {}
    for j, d in enumerate(t.days):
        for s in members[d]:
            wanted += 1
            if s in have and np.isfinite(t.close[have[s], j]).any():
                present += 1
            else:
                absent[s] = absent.get(s, 0) + 1
    return {"member_days": wanted, "present": present, "share": round(present / wanted, 4) if wanted else 0.0,
            "absent_stocks": dict(sorted(absent.items())), "never_available": dict(never)}  # fmt: skip


__all__ = ["SLOTS", "Account", "Dataset", "Datasets", "Gate", "Locked", "Plan", "join", "load_plan"]
