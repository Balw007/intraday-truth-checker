"""Heavy work. Each piece runs in a process of its own, so that it can be cancelled and never slows down the part that follows the
exchange. It tells how far it is, one line at a time."""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from truthchecker.app.place import Place
from truthchecker.app.views import NotThere, Views, results_folder
from truthchecker.app.workspace import Workspace
from truthchecker.core.errors import DataError, TruthError
from truthchecker.data.history import Source
from truthchecker.data.upstream import Upstox
from truthchecker.live import forward
from truthchecker.records.files import write_whole
from truthchecker.research.bench import Bench
from truthchecker.research.experiment import Experiment, look_at_kinds, software
from truthchecker.research.holdout import open_holdout
from truthchecker.research.regimes import load_kinds
from truthchecker.research.selfcheck import CASES, Lab
from truthchecker.research.together import together
from truthchecker.trading.engine import Signals

Say = Callable[[float, str], None]
Done = dict[str, Any]


def test(ws: Workspace, say: Say, strategy: str, note: str = "", again: str = "") -> Done:
    """One experiment. `again`: work it out once more and compare, even if it is on record."""
    say(0.0, "reading the prices")
    bench = ws.bench()
    x = Experiment(ws.rule(strategy, bench), bench, ws.registry(), ws.thresholds, results_folder(ws), say)
    body = x.run(date.today(), again=bool(again), note=note)
    return {"experiment": x.id, "verdict": body["judgement"]["verdict"]}


def quiet(part: float, text: str) -> None:
    """For steps that are too short to be told."""


def _again(ws: Workspace, say: Say, experiment: str, bench: Bench | None = None) -> Experiment:
    """An experiment on record, ready to go on with. The strategy, the prices and the program must still be the same."""
    r = ws.registry()
    plan = r.plan_of(experiment)
    if plan is None:
        raise TruthError(f"there is no experiment {experiment}")
    if bench is None or bench.data.id != plan.body["dataset"]:
        bench = ws.bench(plan.body["dataset"])
    x = Experiment(ws.rule(plan.body["strategy"]["id"], bench), bench, r, ws.thresholds, results_folder(ws), say)
    if x.id != experiment:
        raise TruthError("strategy, broker or settings have changed since this test, so it cannot go on; run it as a new one")
    return x


def look(ws: Workspace, say: Say, experiment: str) -> Done:
    """Results by kind of day."""
    x = _again(ws, say, experiment)
    say(0.3, "sorting the days")
    look_at_kinds(x, load_kinds(ws.place.config / "regimes.yaml"))
    return {"experiment": experiment}


def joint(ws: Workspace, say: Say, *experiments: str) -> Done:
    """Several strategies in one account, each with the setting that looked best."""
    names = sorted(set(experiments))
    if not 2 <= len(names) <= 6:
        raise TruthError("name two to six different experiments")
    parts: dict[str, Signals] = {}
    bench: Bench | None = None
    for k, n in enumerate(names):
        say(k / (len(names) + 1), f"signals of {n}")
        x = _again(ws, quiet, n, bench)
        row = x.registry.result_of(n)
        if row is None or (bench is not None and x.bench is not bench):
            raise TruthError(f"{n} has no result yet, or is about other prices")
        bench = x.bench
        parts[n] = x.signals_on(x.ids.index(row.body["final"]["id"]), bench.t)
    assert bench is not None
    say(0.9, "one account for all")
    out = together(bench, parts)
    series = {"together/" + "+".join(names): out["daily"]}
    ws.registry().chain.append("together", {"experiments": names, "calendar": bench.calendar, "series": series, "result": out})
    return {"experiments": names}


def prices(ws: Workspace, say: Say, mode: str = "", source: Source | None = None) -> Done:
    """Download what is missing, check it, and make a dataset of it.

    mode    ""       five-minute bars of the shares whose splits and bonuses are checked
            all      also the other shares; they are kept, but no dataset takes them
            minutes  one-minute bars, so that the price a minute after each signal is known instead of estimated"""
    if mode not in ("", "all", "minutes"):
        raise TruthError(f"there is no way to download called {mode}")
    actions, size = ws.world().actions, 1 if mode == "minutes" else 5
    symbols = [s for s in ws.universe.stocks if mode == "all" or actions.known(s)]
    source = source or Upstox()
    first, last = ws.plan.development[0], date.today() - timedelta(days=1)
    h, how, wrong = ws.history, {}, {}
    if isinstance(source, Upstox):
        source.limiter.on_wait = lambda s: say(
            -1, f"waiting {s:.0f} seconds, because the price service allows only so many requests"
        )
    for k, sym in enumerate(symbols):
        say(0.8 * k / len(symbols), f"{sym}, {k + 1} of {len(symbols)}")
        try:
            how[sym] = h.refresh(source, sym, size, first, last)
        except TruthError as exc:
            wrong[sym] = str(exc)
    say(0.8, "checking the prices")
    raws, about = {}, {}
    for sym in symbols:
        try:
            raw = h.have(sym, size)
        except DataError as exc:
            wrong[sym], raw = str(exc), None
        if raw is not None and len(raw) and actions.known(sym):
            raws[sym] = raw
            a = h.about(sym, size)
            about[sym] = {"source": a.get("source", ""), "downloads": a.get("downloads", [])[-1:]}
    if not raws:
        raise DataError("no prices came: " + "; ".join(f"{k}: {v}" for k, v in list(wrong.items())[:3]))
    end = max(int(r.day[-1]) for r in raws.values())
    dataset = ws.datasets.freeze(raws, ws.place.config, about, date.fromordinal(end))
    return {"dataset": dataset, "shares": how, "problems": wrong}


def holdout(ws: Workspace, say: Say, *experiments: str) -> Done:
    """The one opening of the locked year."""
    r = ws.registry()
    strategies = {e: _again(ws, quiet, e).strategy for e in experiments}
    say(0.5, "the locked days are read for the first and only time")
    out = open_holdout(ws.now(r), experiments, strategies, ws.datasets, ws.fills)
    return {"rules": {k: v["judgement"]["verdict"] for k, v in out["rules"].items()}}


def plan_ahead(ws: Workspace, say: Say, *experiments: str) -> Done:
    """Start the one forward test of this year."""
    return {"plan": forward.begin(ws.now(ws.registry()), experiments, ws.calendar, ws.own_world().terms()).n}


def end_ahead(ws: Workspace, say: Say) -> Done:
    """The one test at the end of a forward test."""
    out = forward.finish(ws.now(ws.registry()), ws.days(), ws.calendar)
    return {"valid": out["valid"]}


def selfcheck(ws: Workspace, say: Say) -> Done:
    """The program on invented markets in which the truth is known."""
    folder = results_folder(ws)
    lab, rows = Lab(ws.place.config, folder / "selfcheck"), []
    for k, c in enumerate(CASES):
        say(k / len(CASES), c.title)
        found = c.run(lab)
        rows.append(
            {"id": c.id, "group": c.group, "title": c.title, "expected": c.expected, "passed": found.passed, "found": found.text}
        )
    out = {"at": date.today().isoformat(), "software": software(), "cases": rows}
    write_whole(folder / "selfcheck.json", json.dumps(out, indent=1).encode())
    return {"passed": sum(r["passed"] for r in rows), "of": len(rows)}


def verify(ws: Workspace, say: Say) -> Done:
    """Every row of the records, every dataset and every file with trades, compared with their fingerprints."""
    wrong: list[str] = []
    counts = {"rows": 0, "datasets": 0, "files": 0}
    say(0.0, "the records")
    r = ws.registry()
    for chain in (r.chain, ws.days().chain):
        chain.verify()
        counts["rows"] += chain.head()[0]
        if why := chain.renew_copy():
            wrong.append(why)
    all_ = ws.datasets.all()
    for k, m in enumerate(all_):
        say(0.1 + 0.5 * k / len(all_), f"dataset {m['id']}")
        try:
            ws.datasets.verify(str(m["id"]))
            counts["datasets"] += 1
        except DataError as exc:
            wrong.append(str(exc))
    views = Views(ws)
    for e in r.experiments():
        for name in e["result"].body["files"] if e["result"] else {}:
            try:
                views.file(e["experiment"], name)
                counts["files"] += 1
            except NotThere:
                continue  # deleting a file with trades is allowed; the numbers are in the record
            except DataError as exc:
                wrong.append(f"{e['experiment']}: {exc}")
    return {**counts, "problems": wrong}


KINDS: dict[str, Callable[..., Done]] = {
    "test": test, "look": look, "joint": joint, "prices": prices, "holdout": holdout, "plan_ahead": plan_ahead, "end_ahead": end_ahead,
    "selfcheck": selfcheck, "verify": verify,
}  # fmt: skip


def main(root: Path, kind: str, arguments: list[str], ws: Workspace | None = None) -> int:
    """Runs one piece of work and writes one line of JSON for each step."""
    ws = ws or Workspace(Place(root))

    def tell(**line: Any) -> None:
        sys.stdout.write(json.dumps(line) + "\n")
        sys.stdout.flush()

    try:
        tell(done=KINDS[kind](ws, lambda part, text: tell(part=part, text=text), *arguments))
    except TruthError as exc:
        tell(error=str(exc))
        return 1
    return 0


__all__ = ["KINDS", "main"]
