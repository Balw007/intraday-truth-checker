"""Everything the program knows, opened from its folder. Pages, jobs and the live part share this."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from functools import cached_property
from pathlib import Path

from truthchecker.app.place import Choices, Place, load_choices
from truthchecker.app.trained import TITLE, TRAINED, Trained
from truthchecker.core.actions import load_actions
from truthchecker.core.errors import DataError, RuleError
from truthchecker.core.hashing import digest, digest_text
from truthchecker.core.sessions import BAR_MIN, OPEN_MIN, Calendar, load_calendar
from truthchecker.core.ticks import load_ticks
from truthchecker.core.universe import Universe, load_universe
from truthchecker.data.dataset import Datasets, Plan, load_plan
from truthchecker.data.history import History
from truthchecker.live import forward
from truthchecker.live.record import Days, book_name
from truthchecker.live.today import OBSERVATION, Pretend, World
from truthchecker.records.chain import copy_for, copy_name
from truthchecker.research.bench import Bench, conditions, limits_of
from truthchecker.research.experiment import Now, Rule
from truthchecker.research.predictor import Predicted, load_predictor
from truthchecker.research.registry import DEMO, REAL, Registry
from truthchecker.research.thresholds import Thresholds, load_thresholds
from truthchecker.rules.spec import Strategy, load_strategy, shipped
from truthchecker.trading.charges import Charges, load_charges
from truthchecker.trading.fills import FillSettings, load_fills

PREDICTOR = "predictor"
MODELS = {PREDICTOR: "Predictor in front of the shipped rules", TRAINED: TITLE}  # these are no strategy files
# What was known before the lock on 2026 existed. Goes on record when a new record is started.
SEEN = ("afternoon_trend", "failed_breakout", "morning_momentum", "opening_breakout", "stretched_move")
WHY = (
    "The first bot traded these rules, seven with their two targets, and its predictor on all days from 2022 to 24 December 2026 in "
    "the evening of 27 December 2026, before the lock existed. The predictor has no daily results here and counts as one more try."
)


@dataclass(frozen=True)
class Shelf:
    """The strategies that can be tested: those of the program and the owner's own files."""

    good: dict[str, Strategy]
    own: frozenset[str]
    broken: dict[str, str]  # file name and what is wrong with it


class Workspace:
    def __init__(self, place: Place):
        self.place = place

    # --- settings, read once ---------------------------------------------------------------------

    @property
    def choices(self) -> Choices:
        return load_choices(self.place.config)

    @cached_property
    def calendar(self) -> Calendar:
        return load_calendar(self.place.config / "calendar.yaml")

    @cached_property
    def universe(self) -> Universe:
        return load_universe(self.place.config / "stocks.yaml")

    @cached_property
    def plan(self) -> Plan:
        return load_plan(self.place.config / "research.yaml")

    @cached_property
    def thresholds(self) -> Thresholds:
        return load_thresholds(self.place.config / "verdict.yaml")

    @cached_property
    def fills(self) -> FillSettings:
        return load_fills(self.place.config / "fills.yaml")

    def tables(self) -> str:
        """Fingerprint of the rates and lists that change a day but are no choice of the owner."""
        names = ("charges.yaml", "brokerage.yaml", "ticks.yaml", "corporate_actions.yaml", "calendar.yaml", "stocks.yaml")
        return digest({n: digest_text(self.place.config / n) for n in names})[:16]

    def charges(self) -> Charges:
        return load_charges(self.place.config, self.choices.broker)

    # --- strategies ------------------------------------------------------------------------------

    def shelf(self) -> Shelf:
        good, own, broken = dict(shipped()), set(), {}
        for p in sorted(self.place.own.glob("*.yaml")) if self.place.own.exists() else []:
            try:
                s = load_strategy(p)
                if s.doc.id in good or s.doc.id in MODELS:
                    raise RuleError(f"the id {s.doc.id} belongs to another strategy")
            except RuleError as exc:
                broken[p.name] = str(exc)
                continue
            good[s.doc.id] = s
            own.add(s.doc.id)
        return Shelf(good, frozenset(own), broken)

    def rule(self, name: str, bench: Bench) -> Rule:
        """A strategy by its id, ready for an experiment."""
        if name == PREDICTOR:
            settings = load_predictor(self.place.config / "predictor.yaml")
            return Predicted(shipped(), settings, bench.charges, bench.fills, bench.limits.per_stock, bench.flat_bar)
        if name == TRAINED:
            settings = load_predictor(self.place.config / "trained.yaml")
            return Trained(settings, bench.charges, bench.fills, bench.limits.per_stock, bench.flat_bar)
        s = self.shelf().good.get(name)
        if s is None:
            raise RuleError(f"there is no strategy with the id {name!r}")
        return s

    # --- prices ----------------------------------------------------------------------------------

    @property
    def history(self) -> History:
        return History(self.place.prices, self.calendar)

    @property
    def datasets(self) -> Datasets:
        return Datasets(self.place.datasets)

    def newest_dataset(self) -> str | None:
        return next((str(m["id"]) for m in self.datasets.all() if "error" not in m), None)

    def bench(self, dataset: str | None = None) -> Bench:
        dataset = dataset or self.newest_dataset()
        if dataset is None:
            raise DataError("there are no prices to test on yet; download them on the page Data")
        return Bench(self.datasets.load(dataset), self.charges(), self.fills)

    # --- records ---------------------------------------------------------------------------------

    def _record(self, file: str, name: str) -> tuple[Path, Path | None]:
        """The file of a record and of its second copy."""
        path = self.place.records / file
        return path, None if self.place.practice else copy_for(path, name, self.place.second)

    def registry(self) -> Registry:
        """For writing. The whole record is checked when it is opened."""
        demo = self.place.practice
        r = Registry(*self._record("experiments.db", DEMO if demo else REAL), demo=demo)
        if not demo:
            r.mark_seen(SEEN, 1, WHY)
            r.note_others()
        return r

    def now(self, registry: Registry) -> Now:
        """What a verdict depends on today."""
        return Now(registry, self.thresholds, self.charges(), date.today(), conditions(self.fills, self.plan))

    def read_registry(self) -> Registry | None:
        """For pages. None as long as nothing was ever tested."""
        path = self.place.records / "experiments.db"
        if not path.exists():
            return None
        demo = self.place.practice
        return Registry.look(path, demo, None if demo else copy_name(path, REAL, self.place.second))

    def days(self) -> Days:
        demo = self.place.practice
        return Days(*self._record("days.db", book_name(demo)), demo=demo)

    def read_days(self) -> Days | None:
        path = self.place.records / "days.db"
        return Days.look(path, demo=self.place.practice) if path.exists() else None

    def start_anew(self) -> None:
        """A practice day begins with an empty record, or a second one on the same date would be over at once."""
        if not self.place.practice:
            raise DataError("the real records are never emptied")
        for p in (*self.place.records.glob("days.db*"), *(self.place.records / "seen").glob("*_first_seen.npz")):
            p.unlink()

    def back_up(self) -> None:
        """One copy a day of both records, the last ten are kept."""
        for book in (self.registry(), self.days()):
            book.chain.back_up(self.place.records / "backup", date.today())
            book.chain.close()

    # --- live ------------------------------------------------------------------------------------

    def world(self) -> World:
        """Costs and limits of today's settings, or while a forward test is running those it was planned with."""
        registry, own = self.read_registry(), self.own_world()
        plan = forward.running(registry) if registry is not None else None
        if registry is not None:
            registry.chain.close()
        return own if plan is None else own.under(plan.body["terms"])

    def own_world(self) -> World:
        a, c = self.plan.account, self.place.config
        return World(self.calendar, self.universe, load_actions(c / "corporate_actions.yaml"), load_ticks(c / "ticks.yaml"), self.charges(),
                     self.fills, limits_of(a), (self.plan.square_off - OPEN_MIN) // BAR_MIN, self.plan.seed)  # fmt: skip

    def accounts(self, tell: Callable[[str], None] = lambda text: None) -> list[Pretend]:
        """Who trades with pretend money: the rules of a running forward test, then those the owner wants to watch. A watched rule uses
        the setting that looked best in its newest experiment, or else its first one."""
        registry, shelf, out = self.read_registry(), self.shelf(), []
        if registry is not None:
            out = forward.accounts(registry)
        for name in self.choices.follow:
            s = shelf.good.get(name)
            if s is None:
                tell(f"the strategy {name} is not there any more, so it is not followed")
                continue
            values = s.defaults
            for r in registry.results_of_strategy(name) if registry is not None else []:
                plan = registry.plan_of(r.body["experiment"]) if registry is not None else None
                if plan is not None and plan.body["strategy"]["logic"] == s.logic:
                    values = r.body["final"]["values"]
            out.append(Pretend(name, s.doc.title, OBSERVATION, s, values))
        if registry is not None:
            registry.chain.close()
        return out


__all__ = ["MODELS", "PREDICTOR", "SEEN", "Shelf", "Workspace"]
