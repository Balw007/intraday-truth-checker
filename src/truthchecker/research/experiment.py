"""One experiment from plan to verdict.

    plan on record -> trade every setting on the development days -> walk forward -> evidence -> verdict -> result on record

The same inputs give the same experiment number, and running it twice gives the same numbers. A run that breaks off or ends with an
error stays on record, and its settings count as tried.
"""

from __future__ import annotations

import math
import platform
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date
from functools import cache, partial
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from truthchecker import __version__
from truthchecker.core.errors import RegistryBroken
from truthchecker.core.hashing import digest, digest_file, digest_tree
from truthchecker.data.raw import Bools, Floats
from truthchecker.data.tables import Tables
from truthchecker.evidence.blocks import Luck, blocks, luck, luck_of_all, usable
from truthchecker.evidence.metrics import Measures, TradeColumns, exposure, of_days, of_trades
from truthchecker.evidence.overfit import deflated_sharpe, overfit
from truthchecker.evidence.paths import falls, year_orders
from truthchecker.evidence.walk import Walk, daily_sharpe, walk_forward
from truthchecker.records.files import write_whole
from truthchecker.research.bench import DOUBLE, FAVOURABLE, NORMAL, Bench, Outcome, conditions
from truthchecker.research.control import PlainExposure
from truthchecker.research.judge import Evidence, Judgement, Setting, judge
from truthchecker.research.leak import check_no_look_ahead
from truthchecker.research.regimes import Kinds, by_kind, classify
from truthchecker.research.registry import Registry, stored
from truthchecker.research.scenarios import what_if, years
from truthchecker.research.thresholds import Thresholds
from truthchecker.rules.series import TableSeries
from truthchecker.trading.book import Book, as_csv
from truthchecker.trading.charges import ITEMS, Charges
from truthchecker.trading.engine import Signals

Progress = Callable[[float, str], None]
STEP = 1e-7  # results are kept as whole ten-millionths of the capital
LAYERS = ("core", "records", "data", "trading", "rules", "evidence", "research")


@cache
def software() -> dict[str, str]:
    """`code` covers every program file that has a part in a result: another code may give other numbers. Pages and the live part
    are left out, so that a new page does not make every verdict old."""
    package = Path(__file__).resolve().parents[1]
    return {
        "program": __version__, "python": platform.python_version(), "numpy": np.__version__,
        "code": digest([digest_tree(package / k, (".py",)) for k in LAYERS])[:16],
    }  # fmt: skip


def quiet(part: float, text: str) -> None:
    """Progress that nobody looks at."""


class Rule(Protocol):
    """What an experiment needs to know of a strategy."""

    @property
    def logic(self) -> str: ...

    @property
    def doc(self) -> Any: ...

    @property
    def text(self) -> str: ...

    def variants(self) -> list[dict[str, float]]: ...

    def signals(
        self, s: TableSeries, values: Mapping[str, float] | None = None, allowed: Bools | None = None
    ) -> tuple[Signals, dict[str, int]]: ...


class Experiment:
    def __init__(
        self, strategy: Rule, bench: Bench, registry: Registry, th: Thresholds, results: Path, progress: Progress = quiet
    ):
        self.strategy, self.bench, self.registry, self.th, self.results, self.progress = (
            strategy,
            bench,
            registry,
            th,
            results,
            progress,
        )
        bench.stress = th.stress_slippage
        self.settings = strategy.variants()
        self.ids = [digest({"logic": strategy.logic, "values": v, "bench": bench.fingerprint})[:16] for v in self.settings]
        # A renamed copy of a rule is a test of its own, with the same settings, so its tries are not counted twice.
        self.id = "E" + digest({"strategy": strategy.doc.id, "logic": strategy.logic, "settings": self.ids})[:10]
        self._runs: dict[tuple[int, str], Outcome] = {}
        self._exposure = PlainExposure(bench.t, bench.allowed)

    # --- running ---------------------------------------------------------------------------------

    def plan_row(self, note: str = "") -> dict[str, Any]:
        d, b = self.strategy.doc, self.bench
        return {
            "strategy": {"id": d.id, "version": d.version, "title": d.title, "family": d.family, "kind": d.kind, "logic": self.strategy.logic,
                         "text": self.strategy.text},
            "variants": [{"id": i, "values": v} for i, v in zip(self.ids, self.settings, strict=True)],
            "dataset": b.data.id, "broker": b.charges.broker, "charged_as": b.charges.plan.title, "bench": b.fingerprint, "calendar": b.calendar,
            "sessions": [b.days[0].isoformat(), b.days[-1].isoformat(), len(b.days)],
            "thresholds": digest(self.th)[:16], "seed": b.plan.seed, "software": software(), "note": note,
        }  # fmt: skip

    def run(self, today: date, again: bool = False, note: str = "") -> dict[str, Any]:
        """The result as it is on record. With `again` everything is worked out once more and compared."""
        had = self.registry.result_of(self.id)
        if had is not None and not again:
            return had.body
        self.registry.same_periods(self.bench.plan)
        self.registry.plan(self.id, self.plan_row(note))
        try:
            body = self._work(today)
        except Exception as exc:
            self.registry.failed(self.id, f"{type(exc).__name__}: {exc}")
            raise
        if had is not None:
            same = all(digest(had.body[k]) == digest(body[k]) for k in ("series", "evidence", "files"))
            self.registry.chain.append("repeated", {"experiment": self.id, "same": same, "software": software()})
        return self.registry.result(self.id, body).body

    def signals_on(self, k: int, t: Tables) -> Signals:
        """Signals of setting k on any tables: those of the bench, or the same ones cut off at some moment."""
        whole = t is self.bench.t
        series = self.bench.series if whole else TableSeries(t)
        allowed = self.bench.allowed if whole else self.bench.tradable(t)
        signals, _ = self.strategy.signals(series, self.settings[k], allowed)
        return signals

    def outcome(self, k: int, kind: str = NORMAL) -> Outcome:
        if (k, kind) not in self._runs:
            self._runs[k, kind] = self.bench.trade(self.signals_on(k, self.bench.t), kind)
        return self._runs[k, kind]

    def _work(self, today: date) -> dict[str, Any]:
        n = len(self.settings)
        for k in range(n):
            self.progress(0.7 * k / n, f"setting {k + 1} of {n}")
            self.outcome(k)
        series = {i: stored(self.outcome(k).net) for k, i in enumerate(self.ids)}
        x = np.column_stack([np.asarray(series[i], float) for i in self.ids]) * STEP
        th, days = self.th, self.bench.days
        walk = walk_forward(x, days, th.walk_forward.first_test, th.walk_forward.skip_days)
        self.progress(0.7, "checks")
        e, extra = self._evidence(x, walk)
        best = self.ids.index(extra["final"]["id"])
        extra |= self._more(best, x[:, best])
        lasting = self.lasting_points()
        verdict = judge(e, [*self.bench.charges.open_points(days[-1], today), *lasting], th)
        self.progress(0.95, "report")
        body = {
            "strategy": {"id": self.strategy.doc.id, "version": self.strategy.doc.version, "title": self.strategy.doc.title},
            "calendar": self.bench.calendar, "series": series, "evidence": _plain(e), "judgement": verdict.plain(),
            "walk": self._walk_row(walk), "settings": self._settings_table(x), "second_hand_rates": self.bench.charges.second_hand(days[0], days[-1]),
            "coverage": self.bench.data.manifest["coverage"]["share"], "software": software(), "thresholds": digest(th)[:16], "judged_on": today.isoformat(),
            "lasting_points": lasting, "conditions": conditions(self.bench.fills, self.bench.plan), "charged": _charged(self.bench.charges, days[-1]),
            **extra,
        }  # fmt: skip
        body["files"] = self._files(walk, best)
        return body

    def _more(self, best: int, x: Floats) -> dict[str, Any]:
        """Whether the rule looks ahead, which ends the run, and what would have happened under worse conditions."""
        compared = check_no_look_ahead(partial(self.signals_on, best), self.bench.t, self.bench.start, self.bench.plan.seed)
        self.progress(0.9, "what if")
        rows = what_if(self.bench, self.signals_on(best, self.bench.t), self.th)
        return {"look_ahead": {"decisions_compared": compared}, "what_if": rows, "years": years(x, self.th)}

    # --- evidence --------------------------------------------------------------------------------

    def _join(self, walk: Walk, of: Callable[[int], Floats]) -> Floats:
        """One series over the walk-forward quarters, each from the setting that was chosen for it."""
        return np.concatenate(
            [np.zeros(f.end - f.first) if f.chosen is None else of(f.chosen)[f.first : f.end] for f in walk.folds]
        )

    def _evidence(self, x: Floats, walk: Walk) -> tuple[Evidence, dict[str, Any]]:
        th, t = self.th, self.th.test
        length, sample = t.block_days, th.sample
        b, days = blocks(x, length), self.bench.days
        ready = [
            usable(x[:, k], self.outcome(k).active, length, sample.active_days, sample.active_blocks_share)
            for k in range(len(self.ids))
        ]
        best = walk.final if walk.final is not None else int(np.argmax(daily_sharpe(x)))
        tried = self.registry.tried(self.bench.calendar, th, {i: stored(x[:, k]) for k, i in enumerate(self.ids)})
        siblings = [k for k in range(len(self.ids)) if k != best]
        good = [k for k in siblings if ready[k]]
        others = np.column_stack([x[:, good], tried.series]) if tried.series.size else x[:, good]
        by_number = tried.by_number + len(siblings) - len(good)
        final = luck(x[:, best], others, by_number, length, t.draws, t.seed, t.leave_out_below)

        w = self._join(walk, lambda k: x[:, k])
        value = self._join(walk, lambda k: self.outcome(k).value)
        self.progress(0.75, "dearer orders")
        dear = self._join(walk, lambda k: self.outcome(k, DOUBLE).net)
        plain = self._join(walk, self._plain_series)
        by_stock = self._by_stock(walk)
        total = float(w.sum())
        years = _group(w, [d.year for d in days[walk.folds[0].first :]])
        months = _group(w, [(d.year, d.month) for d in days[walk.folds[0].first :]])
        top = math.ceil(len(w) * th.without_best_days_pct / 100)
        paths = falls(w, year_orders(len(w), length, th.drawdown.year_blocks, th.drawdown.paths, t.seed))
        orders = max(len(self.outcome(k).books) for k in walk.used) if walk.used else 1
        by_order = [float(self._join(walk, partial(self._order, o)).mean()) for o in range(orders)]
        evidence = Evidence(
            settings=self._bounds(b.bound(0.975), ready),
            chosen=walk.final is not None,
            active_days=int(self.outcome(best).active.sum()),
            enough=ready[best],
            luck=final.corrected,
            tried=final.compared + final.clear_losers + final.by_number,
            walk_luck=self._alone(w).alone,
            walk_mean=float(w.mean()),
            walk_active_days=int((value > 0).sum()),
            walk_enough=usable(w, value > 0, length, sample.active_days, sample.active_blocks_share),
            stress_mean=float(dear.mean()),
            without_best_days=total - float(np.sort(w)[len(w) - top :].sum()),
            left_without_best_stock=(total - float(by_stock.max()) / self.bench.capital) / total if total > 0 else 0.0,
            without_best_year=total - max(years.values()),
            after_gap=float(w.mean()) - th.gap.loss_pct / 100 / th.gap.once_in_days * float(value.mean()),
            fall=float(np.quantile(paths, th.drawdown.quantile)),
            months=sum(v > 0 for v in months.values()) / len(months),
            control_luck=self._alone(w - plain).alone,
            worst_order_mean=min(by_order),
        )
        few = overfit(x)
        everything = np.column_stack([x, tried.series]) if tried.series.size else x
        rest = everything.std(axis=0) > 0
        variance = float(np.var(daily_sharpe(everything[:, rest]), ddof=1)) if rest.sum() > 1 else 0.0
        return evidence, {
            "final": {
                "id": self.ids[best],
                "values": self.settings[best],
                "chosen": walk.final is not None,
                "luck": _plain(final),
            },
            "for_information": {
                "overfitting": None if few is None else _plain(few),
                "deflated_sharpe": deflated_sharpe(x[:, best], evidence.tried, variance),
                "plain_exposure_a_day": float(plain.mean()),
            },
            "walk_series": stored(w),
            "measures": self._measures(self.walk_books(walk), w, walk.folds[0].first),
            "in_hindsight": self._measures(list(self.outcome(best).books), x[:, best], 0),
            "by_stock": {self.bench.t.symbols[i]: round(float(v), 2) for i, v in enumerate(by_stock) if v},
            "by_year": {str(k): v for k, v in years.items()},
            "by_month": {f"{k[0]}-{k[1]:02d}": v for k, v in months.items()},
            "possible_falls": {f"{q:g}": float(np.quantile(paths, q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95, 0.99)},
        }

    def _alone(self, x: Floats) -> Luck:
        t = self.th.test
        return luck(x, None, 0, t.block_days, t.draws, t.seed)

    def _order(self, o: int, k: int) -> Floats:
        """Setting k with the order of service o. Where money never ran short there is only one."""
        by_order = self.outcome(k).by_order
        return np.asarray(by_order[min(o, len(by_order) - 1)])

    def _plain_series(self, k: int) -> Floats:
        r = self.outcome(k)
        return np.mean([self._exposure.expected(b, len(r.net)) for b in r.books], axis=0) / self.bench.capital

    def _by_stock(self, walk: Walk) -> Floats:
        n = len(self.bench.t.symbols)
        parts = [self.outcome(f.chosen).by_stock(n, f.first, f.end) for f in walk.folds if f.chosen is not None]
        return np.sum(parts, axis=0) if parts else np.zeros(n)

    def _bounds(self, upper: Floats, ready: Sequence[bool]) -> tuple[Setting, ...]:
        """Upper ends of what the data allow. Cheaper orders are only looked at when that could make a difference."""
        edge = self.th.smallest_edge_bps / 1e4
        need = [edge * float(self.outcome(k).value.mean()) for k in range(len(self.ids))]
        cheap: dict[int, tuple[float, float]] = {}
        if all(r and u < d for r, u, d in zip(ready, upper, need, strict=True)):
            for done, k in enumerate(sorted(range(len(need)), key=lambda j: need[j] - upper[j])):
                self.progress(0.8 + 0.1 * done / len(need), "cheaper orders")
                r = self.outcome(k, FAVOURABLE)
                cheap[k] = float(blocks(r.net, self.th.test.block_days).bound(0.975)[0]), edge * float(r.value.mean())
                if cheap[k][0] >= cheap[k][1]:
                    break
        return tuple(Setting(i, float(upper[k]), need[k], ready[k], *cheap.get(k, (None, None))) for k, i in enumerate(self.ids))

    def lasting_points(self) -> list[str]:
        """What is wrong with the prices of this test. It stands between any strategy and a good verdict, whatever the day."""
        b, out = self.bench, []
        if not b.costs().measured_delay:
            out.append("how far prices move between a signal and the order is estimated from five-minute prices, not measured")
        share = float(b.data.manifest["coverage"]["share"])
        if share < self.th.coverage:
            out.append(
                f"the data hold {share:.0%} of the index as it was; shares that left it are missing, which flatters every result"
            )
        if b.data.manifest["stock_list_status"] != "VERIFIED":
            out.append("the list of shares that belonged to the index is not confirmed from the exchange's own files")
        return out

    # --- for the report --------------------------------------------------------------------------

    def walk_books(self, walk: Walk) -> list[Book]:
        """Trades of the walk-forward quarters, one book per order of service."""
        n = max((len(self.outcome(k).books) for k in walk.used), default=1)
        out = []
        for o in range(n):
            parts = []
            for f in walk.folds:
                if f.chosen is not None:
                    books = self.outcome(f.chosen).books
                    b = books[min(o, len(books) - 1)]
                    parts.append(b.take((b.day >= f.first) & (b.day < f.end)))
            fields = Book.__dataclass_fields__
            out.append(Book(*(np.concatenate([getattr(p, f) for p in parts]) for f in fields)) if parts else Book.of([]))
        return out

    def _measures(self, books: list[Book], x: Floats, first: int) -> dict[str, Any]:
        """`x`: daily results of the sessions from `first` on, `books`: the trades of those sessions."""
        days, capital = len(x), self.bench.capital
        trades = [of_trades(columns(b), days, capital) for b in books]
        held = np.mean([b.held(len(self.bench.days))[first:] for b in books], axis=0)
        fees = np.mean([b.charges.sum(axis=0) if len(b) else np.zeros(len(ITEMS)) for b in books], axis=0)
        n = sum(len(b) for b in books)
        return {
            "days": of_days(x), "trades": _average(trades), "exposure": exposure(held, capital),
            "charges": {k: float(v) for k, v in zip(ITEMS, fees, strict=True)},
            "doubtful": sum(int(b.doubtful.sum()) for b in books) / n if n else 0.0,
            "sessions": [self.bench.days[first].isoformat(), self.bench.days[-1].isoformat()],
            "orders_of_service": len(books),
        }  # fmt: skip

    def _settings_table(self, x: Floats) -> list[dict[str, Any]]:
        out = []
        for k, i in enumerate(self.ids):
            r, d = self.outcome(k), of_days(x[:, k])
            t = _average([of_trades(columns(b), len(x), self.bench.capital) for b in r.books])
            out.append({
                "id": i, "values": self.settings[k], "a_year": d["a_year"], "sharpe": d["sharpe"], "largest_fall": d["largest_fall"],
                "trades": t["trades"], "expectancy_bps": t.get("expectancy_bps"), "before_costs_bps": t.get("before_costs_bps"),
                "win_rate": t.get("win_rate"), "profit_factor": t.get("profit_factor"), "refused": r.refused, "most_used": r.most_used,
                "stopped_days": r.stopped_days,
            })  # fmt: skip
        return out

    def _walk_row(self, walk: Walk) -> list[dict[str, Any]]:
        d = self.bench.days
        return [
            {"quarter": f.name, "chosen_on_days_before": d[f.train_end].isoformat(), "from": d[f.first].isoformat(), "to": d[f.end - 1].isoformat(),
             "id": None if f.chosen is None else self.ids[f.chosen], "values": None if f.chosen is None else self.settings[f.chosen]}
            for f in walk.folds
        ]  # fmt: skip

    def _files(self, walk: Walk, best: int) -> dict[str, str]:
        """Every trade, for a spreadsheet: of the walk-forward quarters, and of the setting that looks best in hindsight. With several
        orders of service the first one."""
        folder = self.results / self.id
        folder.mkdir(parents=True, exist_ok=True)
        out = {}
        for name, b in (
            ("trades_walk_forward.csv", self.walk_books(walk)[0]),
            ("trades_best_in_hindsight.csv", self.outcome(best).books[0]),
        ):
            write_whole(folder / name, as_csv(b, self.bench.t, self.bench.days).encode("utf-8-sig"))
            out[name] = digest_file(folder / name)
        return out


def look_at_kinds(x: Experiment, kinds: Kinds) -> dict[str, Any]:
    """Results of the chosen setting by kind of day. Opening this table is searching, so every kind goes on record as one more try:
    the same rule, traded only on such days."""
    had = [r.body for r in x.registry.chain.rows("looked") if r.body["experiment"] == x.id]
    if had:
        return had[-1]
    body = x.registry.result_of(x.id)
    if body is None:
        raise RegistryBroken("there is no result to look at yet")
    final = body.body["final"]["id"]
    r = x.outcome(x.ids.index(final))
    table = {q: {k: on[x.bench.start :] for k, on in cells.items()} for q, cells in classify(x.bench.t, kinds).items()}
    net = np.asarray(body.body["series"][final], float) * STEP
    rows = by_kind(net, r.value, table, x.th.test)
    series = {f"{final}/{q}/{k}": stored(np.where(on, net, 0.0)) for q, cells in table.items() for k, on in cells.items()}
    row = {
        "experiment": x.id,
        "setting": final,
        "calendar": x.bench.calendar,
        "kinds": rows,
        "series": series,
        "rules": digest(kinds)[:16],
    }
    return x.registry.chain.append("looked", row).body


def columns(b: Book) -> TradeColumns:
    return TradeColumns(b.net, b.value, b.before_costs, b.slippage, b.fees, b.minutes)


def _average(rows: list[Measures]) -> Measures:
    """Over the orders of service. A measure that one of them does not have is left out."""
    if len(rows) == 1:
        return rows[0]
    keys = [k for k in max(rows, key=len) if all(r.get(k) is not None for r in rows)]
    return {k: float(np.mean([float(r[k] or 0) for r in rows])) for k in keys}


def _group(x: Floats, keys: Sequence[Any]) -> dict[Any, float]:
    out: dict[Any, float] = {}
    for v, k in zip(x.tolist(), keys, strict=True):
        out[k] = out.get(k, 0.0) + v
    return out


def _plain(x: Any) -> dict[str, Any]:
    return {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in asdict(x).items()}


@dataclass(frozen=True)
class Now:
    """What a verdict depends on besides the result itself: everything tried since, the limits, the charges as they are known today
    for the broker in the settings, and the day."""

    registry: Registry
    th: Thresholds
    charges: Charges
    today: date
    conditions: str  # of the slippage and the account in use, see `bench.conditions`


def _charged(c: Charges, last: date) -> dict[str, Any]:
    return {"until": last.isoformat(), "plan": c.plan.title, "numbers": digest(c.numbers(last))[:16]}


def points_now(body: Mapping[str, Any], now: Now) -> list[str]:
    """What stands between a result and a good verdict today. Rates grow old, and the owner may have named a broker since."""
    if "charged" not in body:  # an early version of the program did not keep this
        return list(body["judgement"]["open_points"])
    then = body["charged"]
    last = date.fromisoformat(then["until"])
    if not same_charges(body, now):
        name = now.charges.plan.title
        return [f"it was tested with the charges of {then['plan']}; test it again with those of {name}", *body["lasting_points"]]
    return [*now.charges.open_points(last, now.today), *body["lasting_points"]]


def same_charges(body: Mapping[str, Any], now: Now) -> bool:
    then = body.get("charged")
    return then is not None and _charged(now.charges, date.fromisoformat(then["until"]))["numbers"] == then["numbers"]


_last_crowd: list[tuple[Any, dict[str, tuple[bool, float, float]]]] = []  # the newest answer, for pages with many tests


def _crowd(calendar: str, now: Now) -> dict[str, tuple[bool, float, float]]:
    """Every usable setting on record against all others, worked out once."""
    key = (now.registry.chain.head()[1], calendar, digest([now.th.test, now.th.sample]))
    kept = next((v for k, v in _last_crowd if k == key), None)
    if kept is None:
        all_, t = now.registry.tried(calendar, now.th), now.th.test
        kept = {}
        if all_.ids:
            inside, alone, best = luck_of_all(all_.series, t.block_days, t.draws, t.seed, t.leave_out_below)
            kept = {k: (bool(i), float(a), float(b)) for k, i, a, b in zip(all_.ids, inside, alone, best, strict=True)}
        _last_crowd[:] = [(key, kept)]
    return kept


def luck_now(body: Mapping[str, Any], now: Now) -> Luck:
    """How easily chance reaches this result, allowing for everything on record today."""
    th, final = now.th, body["final"]["id"]
    x = np.asarray(body["series"][final], float) * STEP
    tried, all_ = now.registry.tried(body["calendar"], th, {final: body["series"][final]}), _crowd(body["calendar"], now)
    if final not in all_:
        return luck(x, tried.series, tried.by_number, th.test.block_days, th.test.draws, th.test.seed, th.test.leave_out_below)
    _, alone, best = all_[final]
    compared = sum(all_[k][0] for k in tried.ids)
    t = float(blocks(x, th.test.block_days).t[0])
    return Luck(alone, min(1.0, best + tried.by_number * alone), t, compared + 1, len(tried.ids) - compared, tried.by_number)


def judge_again(body: Mapping[str, Any], now: Now) -> tuple[Judgement, bool]:
    """The verdict as it would be today, when more has been tried since. The second value says whether program, limits, slippage or account changed, so
    that the experiment has to be run again before its verdict means anything."""
    raw, th, fresh = body["evidence"], now.th, luck_now(body, now)
    e = Evidence(**{**raw, "settings": tuple(Setting(**s) for s in raw["settings"])})
    e = Evidence(**{**vars(e), "luck": fresh.corrected, "tried": fresh.compared + fresh.clear_losers + fresh.by_number})
    old = (body["software"]["code"], body["thresholds"], body.get("conditions")) != (
        software()["code"],
        digest(th)[:16],
        now.conditions,
    )
    return judge(e, points_now(body, now), th), old


__all__ = [
    "STEP",
    "Experiment",
    "Now",
    "Rule",
    "columns",
    "judge_again",
    "look_at_kinds",
    "luck_now",
    "points_now",
    "same_charges",
    "software",
]
