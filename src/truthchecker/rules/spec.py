"""A strategy file: what it may contain, how it is checked, and how it becomes signals."""

from __future__ import annotations

import ast
import itertools
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Literal

import numpy as np

from truthchecker.core.errors import ConfigError, RuleError
from truthchecker.core.hashing import digest
from truthchecker.core.sessions import BAR_MIN, SLOTS
from truthchecker.core.settings import Clock, build, parse_yaml, show_clock
from truthchecker.data.raw import Bools, Floats, Ints
from truthchecker.rules.language import (
    CONDITION,
    LANGUAGE_VERSION,
    NUMBER,
    YES,
    Array,
    Names,
    check,
    parse,
    sessions,
    used_names,
    work_out,
)  # fmt: skip
from truthchecker.rules.series import FIELDS, FUNCTIONS, PRICE_FIELDS, SERIES_VERSION, TableSeries
from truthchecker.trading.engine import NEVER, Signals

MAX_FILE = 64 * 1024
MAX_VARIANTS = 30
ENGINE_VERSION = 1  # raise it when a change makes the same strategy trade differently

Kind = Literal[
    "opening-range breakout",
    "momentum",
    "trend following",
    "mean reversion",
    "volatility breakout",
    "volume confirmation",
    "other",
]
Text = str | int | float  # an expression; a plain number is one too


@dataclass(frozen=True)
class Param:
    value: float
    min: float
    max: float
    values: tuple[float, ...] = ()  # what a search tries; written as `try` in the file
    about: str = ""

    def __post_init__(self) -> None:
        if not all(self.min <= v <= self.max for v in (self.value, *self.values)):
            raise ConfigError("the value and all values to try must lie between min and max")
        if len(set(self.values)) != len(self.values):
            raise ConfigError("a value to try is there twice")


@dataclass(frozen=True)
class Entry:
    start: Clock  # `from`: first and last moment of decision, which is the end of a bar
    until: Clock
    long: Text | None = None
    short: Text | None = None
    per_day: int = 1
    pause: int = 12  # bars between two signals in one stock
    rank: Text | None = None  # who is served first when money is short
    max_chase: float = 0.5

    def __post_init__(self) -> None:
        if self.long is None and self.short is None:
            raise ConfigError("a strategy needs a `long` or a `short` condition")
        if not 560 <= self.start <= self.until <= 895 or (self.start % 5 or self.until % 5):
            raise ConfigError("`from` and `until` must be full five minutes between 09:20 and 14:55, in this order")
        if not 1 <= self.per_day <= 5 or not 1 <= self.pause <= SLOTS or not 0 < self.max_chase <= 1:
            raise ConfigError("per_day must be 1 to 5, pause 1 to 75, max_chase above 0 and at most 1")


@dataclass(frozen=True)
class SideExit:
    stop: Text | None = None  # a price
    target: Text | None = None  # a price
    when: Text | None = None  # leave at the next price after a bar in which this holds


@dataclass(frozen=True)
class Exit:
    long: SideExit = field(default_factory=SideExit)
    short: SideExit = field(default_factory=SideExit)
    stop_distance: Text | None = None  # rupees from the signal price, for both sides
    target_distance: Text | None = None
    hold: int | None = None  # most bars in the market


@dataclass(frozen=True)
class Document:
    schema: int
    id: str
    version: int
    title: str
    family: str
    kind: Kind
    about: str
    entry: Entry
    exit: Exit
    params: dict[str, Param] = field(default_factory=dict)
    let: dict[str, Text] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.schema != 1:
            raise ConfigError("expected schema 1")
        for name, x in (("id", self.id), ("family", self.family)):
            if not re.fullmatch(r"[a-z][a-z0-9_]{2,40}", x):
                raise ConfigError(f"{name} must be 3 to 41 small letters, digits and _, starting with a letter")
        if not 1 <= self.version <= 9999 or not self.title.strip() or len(self.title) > 80 or len(self.about) > 2000:
            raise ConfigError("version must be 1 to 9999, the title 1 to 80 characters, `about` at most 2,000")


Values = Mapping[str, float]


class Strategy:
    """A checked strategy file."""

    def __init__(self, text: str, where: str = "strategy"):
        if len(text.encode()) > MAX_FILE:
            raise RuleError(f"{where}: a strategy file has at most 64 KB")
        self.text = text
        try:
            self.doc = build(Document, _renamed(parse_yaml(text, where)), where)
        except ConfigError as exc:  # with the names as they are written in the file
            raise RuleError(re.sub(r"\bstart\b(?=, until)", "from", re.sub(r"\bvalues\b(?=, about)", "try", str(exc)))) from None
        self._trees: dict[str, ast.expr] = {}
        self._let: dict[str, str] = {}
        self._check(where)

    # --- checking --------------------------------------------------------------------------------

    def _names(self, values: Values) -> Names:
        return Names(FIELDS, PRICE_FIELDS, FUNCTIONS, values, self._let)

    def _check(self, where: str) -> None:
        d = self.doc
        for name in [*d.params, *d.let]:
            if (
                not re.fullmatch(r"[a-z][a-z0-9_]{0,30}", name)
                or name in FIELDS
                or name in FUNCTIONS
                or name in ("and", "or", "not", "if", "in", "is")
            ):
                raise RuleError(f"{where}: {name!r} cannot be used as a name")
            if name in d.params and name in d.let:
                raise RuleError(f"{where}: {name!r} is a parameter and a named series")
        if len(d.params) > 12 or len(d.let) > 40:
            raise RuleError(f"{where}: at most 12 parameters and 40 named series")
        names = self._names(self.defaults)
        for name, text in d.let.items():
            tree = parse(text, f"{where}, let {name}")
            self._let[name] = check(tree, names, f"let {name}")
            self._trees[f"let {name}"] = tree
        parts: list[tuple[str, Text | None, str]] = [
            ("entry long", d.entry.long, CONDITION), ("entry short", d.entry.short, CONDITION), ("rank", d.entry.rank, NUMBER),
            ("stop distance", d.exit.stop_distance, NUMBER), ("target distance", d.exit.target_distance, NUMBER),
        ]  # fmt: skip
        for side, e in (("long", d.exit.long), ("short", d.exit.short)):
            parts += [
                (f"{side} stop", e.stop, NUMBER),
                (f"{side} target", e.target, NUMBER),
                (f"{side} leave when", e.when, CONDITION),
            ]
        for name, text_, kind in parts:
            if text_ is not None:
                tree = parse(text_, name)
                got = check(tree, names, name)
                if got != kind:
                    raise RuleError(f"{name} must be a {kind}, but is a {got}")
                self._trees[name] = tree
        for side in ("long", "short"):
            for what in ("stop", "target"):
                if f"{side} {what}" in self._trees and f"{what} distance" in self._trees:
                    raise RuleError(f"give either a {what} price or a {what} distance, not both")
        if d.exit.hold is not None and not 1 <= d.exit.hold <= SLOTS:
            raise RuleError("hold must be 1 to 75 bars")
        used = set().union(*(used_names(t) for t in self._trees.values())) if self._trees else set()
        idle = [n for n in (*d.params, *d.let) if n not in used]
        if idle:
            raise RuleError(f"{', '.join(idle)}: defined but never used, so changing it would do nothing")
        many = math.prod(len(p.values) or 1 for p in d.params.values())
        if many > MAX_VARIANTS:
            raise RuleError(f"{many} combinations to try; at most {MAX_VARIANTS} are allowed")
        for v in self.variants():  # every value of a search must fit, for example whole numbers where one counts bars
            self.warm_up(v)

    # --- variants --------------------------------------------------------------------------------

    @property
    def defaults(self) -> dict[str, float]:
        return {k: p.value for k, p in self.doc.params.items()}

    def variants(self) -> list[dict[str, float]]:
        """Every combination a search tries, in a fixed order. Without values to try there is one: the defaults."""
        axes = [[(k, v) for v in (p.values or (p.value,))] for k, p in self.doc.params.items()]
        return [dict(combo) for combo in itertools.product(*axes)]

    @cached_property
    def logic(self) -> str:
        """Fingerprint of everything that decides trades, apart from parameter values and texts for people."""
        d = self.doc
        return digest({
            "language": LANGUAGE_VERSION, "series": SERIES_VERSION, "engine": ENGINE_VERSION, "let": {k: str(v) for k, v in d.let.items()},
            "entry": d.entry, "exit": d.exit, "params": sorted(d.params),
        })  # fmt: skip

    def _values(self, given: Values | None) -> dict[str, float]:
        """The defaults with other values in their place. A name or value that does not belong to the strategy is refused."""
        for k, v in (given or {}).items():
            p = self.doc.params.get(k)
            if p is None or not p.min <= v <= p.max:
                raise RuleError(f"{self.doc.id}: {k} = {v} is not a parameter within its limits")
        return {**self.defaults, **(given or {})}

    def warm_up(self, values: Values) -> int:
        """Sessions before a day that the rule looks at."""
        names = self._names(values)
        out = 0
        for where, tree in self._trees.items():
            check(tree, names, where)
            out = max(out, sessions(tree, names))
        return out

    # --- signals ---------------------------------------------------------------------------------

    def signals(
        self, s: TableSeries, values: Values | None = None, allowed: Bools | None = None
    ) -> tuple[Signals, dict[str, int]]:
        """All signals of one variant, and how many were dropped and why. `allowed`: stock-days that may be traded."""
        values = self._values(values)
        names, t = self._names(values), s.t
        let: dict[str, Array] = {}
        shape = s.good.shape

        def of(name: str) -> Array | None:
            tree = self._trees.get(name)
            return None if tree is None else np.broadcast_to(work_out(tree, s, names, let), shape)

        for name in self.doc.let:
            let[name] = work_out(self._trees[f"let {name}"], s, names, let)
        e = self.doc.entry
        ends = np.arange(SLOTS) * BAR_MIN + 560
        free = (
            s.good
            & t.trading
            & (t.member if allowed is None else t.member & allowed)[:, :, None]
            & (ends >= e.start)
            & (ends <= e.until)
        )
        never = np.zeros(shape, np.int8)
        up, down = (x if x is not None else never for x in (of("entry long"), of("entry short")))
        both = (up == YES) & (down == YES) & free
        way = np.where((up == YES) & free, 1, 0) - np.where((down == YES) & free, 1, 0)
        stock, day, bar = _first_signals(way, e.per_day, e.pause)
        side = way[stock, day, bar].astype(np.int64)
        price = t.close[stock, day, bar]
        dropped = {"both sides at once": int(both.any(axis=2).sum())} if both.any() else {}

        def level(what: str) -> Floats:
            out = np.full(len(stock), np.nan)
            distance = of(f"{what} distance")
            if distance is not None:
                size = distance[stock, day, bar]
                out = price + (side if what == "target" else -side) * np.where(size > 0, size, np.nan)
            for k, name in ((1, "long"), (-1, "short")):
                x = of(f"{name} {what}")
                if x is not None:
                    out = np.where(side == k, x[stock, day, bar], out)
            return _on_tick(out, t.tick[stock, day], side if what == "target" else -side)

        stop, target = level("stop"), level("target")
        wants_stop = np.where(side > 0, *(self._has(f"{k} stop", "stop distance") for k in ("long", "short")))
        wants_target = np.where(side > 0, *(self._has(f"{k} target", "target distance") for k in ("long", "short")))
        bad_stop = wants_stop & ~((price - stop) * side > 0)
        bad_target = wants_target & ~((target - price) * side > 0)
        keep = np.isfinite(price) & ~bad_stop & ~bad_target
        for name, bad in (("no sensible stop", bad_stop), ("no sensible target", bad_target & ~bad_stop)):
            if bad.any():
                dropped[name] = int(bad.sum())
        rank = of("rank")
        ranks = (
            np.zeros(len(stock))
            if rank is None
            else np.nan_to_num(rank[stock, day, bar], nan=-1e300, posinf=1e300, neginf=-1e300)
        )
        hold = np.full(len(stock), self.doc.exit.hold or NEVER, np.int64)
        order = np.lexsort((stock, bar, day))
        k = order[keep[order]]
        leave = self._leave(of, stock, day, bar, side)
        out = Signals(stock[k], day[k], bar[k], side[k], price[k], stop[k], target[k], leave[k], hold[k], ranks[k], e.max_chase)
        return out, dropped

    def _has(self, *names: str) -> bool:
        return any(n in self._trees for n in names)

    def _leave(self, of: Any, stock: Ints, day: Ints, bar: Ints, side: Ints) -> Ints:
        """First bar from the entry on at whose close the exit condition holds."""
        out = np.full(len(stock), NEVER, np.int64)
        for k, name in ((1, "long"), (-1, "short")):
            c = of(f"{name} leave when")
            if c is None:
                continue
            at = np.where(c == YES, np.arange(SLOTS), NEVER)
            following = np.minimum.accumulate(at[:, :, ::-1], axis=2)[:, :, ::-1]
            mine = (side == k) & (bar + 1 < SLOTS)
            out[mine] = following[stock[mine], day[mine], bar[mine] + 1]
        return out

    # --- for people ------------------------------------------------------------------------------

    def in_words(self, values: Values | None = None) -> list[str]:
        """The rule as short sentences, so that a reader sees what is really tested."""
        v = self._values(values)
        d, e = self.doc, self.doc.entry
        out = [f"{k} = {t}" for k, t in d.let.items()]
        for name, text in (("Buy", e.long), ("Sell short", e.short)):
            if text is not None:
                out.append(f"{name} when {text}")
        out.append(f"Decisions from {show_clock(e.start)} to {show_clock(e.until)}, at most {e.per_day} a day in one stock")
        for name, x in (("long", d.exit.long), ("short", d.exit.short)):
            for what, text in (("Stop", x.stop), ("Target", x.target), ("Leave", x.when)):
                if text is not None:
                    out.append(f"{what} for {name} trades: {'when ' if what == 'Leave' else ''}{text}")
        for what, text in (("Stop", d.exit.stop_distance), ("Target", d.exit.target_distance)):
            if text is not None:
                out.append(f"{what} at a distance of {text}")
        if d.exit.hold:
            out.append(f"Leave after {d.exit.hold * BAR_MIN} minutes at the latest")
        if v:
            out.append("With " + ", ".join(f"{k} = {x:g}" for k, x in v.items()))
        return out


def _renamed(raw: dict[str, Any]) -> dict[str, Any]:
    """`from` and `try` are words of Python, so they have other names inside."""
    out = dict(raw)
    inner = [("entry", raw.get("entry"), "start", "from")]
    inner += (
        [(f"params, {n}", p, "values", "try") for n, p in raw["params"].items()] if isinstance(raw.get("params"), dict) else []
    )
    for where, part, name, right in inner:
        if isinstance(part, dict) and name in part:
            raise ConfigError(f"{where}: unknown key {name!r}; it is called {right!r}")
    if isinstance(raw.get("entry"), dict):
        out["entry"] = {("start" if k == "from" else k): v for k, v in raw["entry"].items()}
    if isinstance(raw.get("params"), dict):
        out["params"] = {
            n: {("values" if k == "try" else k): v for k, v in p.items()} if isinstance(p, dict) else p
            for n, p in raw["params"].items()
        }
    return out


def _first_signals(way: Array, per_day: int, pause: int) -> tuple[Ints, Ints, Ints]:
    """The first signal of each stock and day, and further ones after a pause."""
    found = way != 0
    out = []
    for _ in range(per_day):
        stock, day = np.nonzero(found.any(axis=2))
        bar = found.argmax(axis=2)[stock, day]
        out.append((stock, day, bar))
        if per_day > 1:
            found = found.copy()
            blocked = np.arange(SLOTS) < bar[:, None] + pause
            found[stock, day] &= ~blocked
    stock, day, bar = (np.concatenate([o[k] for o in out]) for k in range(3))
    return stock, day, bar


def _on_tick(price: Floats, tick: Floats, way: Ints) -> Floats:
    """The nearest price the exchange accepts, further away in the direction `way`. Tiny errors of calculation do not count."""
    steps = price / tick
    near = np.round(steps)
    moved = np.where(np.abs(steps - near) < 1e-6, near, np.where(way > 0, np.ceil(steps), np.floor(steps)))
    return np.asarray(np.round(moved * tick * 100) / 100)


def load_strategy(path: Path) -> Strategy:
    try:
        return Strategy(path.read_text(encoding="utf-8"), path.name)
    except (OSError, UnicodeDecodeError) as exc:
        raise RuleError(f"{path.name} cannot be read ({type(exc).__name__})") from None


def shipped() -> dict[str, Strategy]:
    """Strategies that come with the program, by id."""
    out = {}
    for p in sorted((Path(__file__).parent / "shipped").glob("*.yaml")):
        s = load_strategy(p)
        if s.doc.id != p.stem or s.doc.id in out:
            raise RuleError(f"{p.name}: the id must be the name of the file")
        out[s.doc.id] = s
    return out
