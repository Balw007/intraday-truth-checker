"""What the pages show, as plain data. Everything is read from the records and the settings; nothing is made up or left out here."""

from __future__ import annotations

import csv
import io
import json
import threading
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from truthchecker.app.workspace import MODELS, Workspace
from truthchecker.core.errors import DataError, RuleError, TruthError
from truthchecker.core.hashing import digest, digest_file, digest_text
from truthchecker.live import forward
from truthchecker.live.quality import quality
from truthchecker.live.record import Days
from truthchecker.records.chain import COPY_GONE, Chain, Row
from truthchecker.research.experiment import STEP, Now, judge_again, luck_now, points_now, same_charges, software
from truthchecker.research.holdout import standing
from truthchecker.research.judge import REJECTED, as_it_stands
from truthchecker.research.registry import Registry
from truthchecker.rules.series import FIELDS, FUNCTIONS
from truthchecker.rules.spec import Strategy, shipped
from truthchecker.trading.charges import ITEMS, UNKNOWN, load_charges
from truthchecker.trading.fills import describe as describe_costs

Json = dict[str, Any]
MEASURED = ("selfcheck.json", "calibration.json")


class NotThere(TruthError):
    """Something was asked for that is not on record."""


class Views:
    def __init__(self, ws: Workspace):
        self.ws = ws
        self._kept: dict[tuple[Any, ...], Any] = {}  # answers that only change with the record
        self._one = threading.Lock()  # a page that is loaded twice does not start the same work twice

    # --- tests -----------------------------------------------------------------------------------

    def overview(self) -> Json:
        ws, r = self.ws, self.ws.read_registry()
        newest, rows = ws.newest_dataset(), []
        shelf = ws.shelf()
        titles = {k: (s.doc.title, s.doc.kind, k in shelf.own, s.logic) for k, s in shelf.good.items()}
        found = {str(e["strategy"]): e for e in reversed(self.experiments()) if e["state"] == "done"} if r else {}
        for k, (title, kind, own, logic) in titles.items():
            e = found.pop(k, None)
            rows.append(
                {"id": k, "title": title, "kind": kind, "own": own, "test": None if e is None or e["logic"] != logic else e}
            )
        rows += [{"id": k, "title": e["title"], "kind": "", "own": False, "test": e} for k, e in found.items() if k in MODELS]
        rows += [
            {"id": k, "title": title, "kind": "", "own": False, "test": None}
            for k, title in MODELS.items()
            if not any(x["id"] == k for x in rows)
        ]
        opening = r.opening() if r else None
        years = [d.year for d in ws.plan.holdout]
        out = {
            "strategies": rows, "broken": shelf.broken, "dataset": newest, "broker": ws.choices.broker,
            "tried": r.number_of_tries() + r.tries_elsewhere() if r else 0, "tried_elsewhere": r.tries_elsewhere() if r else 0,
            "tests": len(self.experiments()) if r else 0,
            "locked": {"year": years[0], "opened_on": opening.body["opened_on"] if opening else None, "seen": len(r.seen()) if r else 0},
            "forward": self._forward(r), "measured": self.measured(),
        }  # fmt: skip
        if r:
            r.chain.close()
        return out

    def _forward(self, r: Registry | None) -> Json | None:
        plan, days = (forward.running(r) if r else None), self.ws.read_days()
        if plan is None or days is None:
            return None
        return forward.progress(plan, days, self.ws.calendar, date.today())

    def experiments(self) -> list[Json]:
        """Every experiment on record, newest first, with its verdict as it is now."""
        r = self.ws.read_registry()
        if r is None:
            return []
        try:
            now = self.ws.now(r)
            settings = digest([now.th, now.charges.broker, now.charges.rates, now.charges.plan])
            key = ("experiments", r.chain.head(), settings, now.today, software()["code"])
            with self._one:
                if key not in self._kept:
                    self._kept = {k: v for k, v in self._kept.items() if k[0] != "experiments"}
                    self._kept[key] = [self._short(now, e) for e in r.experiments()]
                found, newest = self._kept[key], self.ws.newest_dataset()
            return [{**e, "other_prices": e["dataset"] != newest} for e in found]
        finally:
            r.chain.close()

    def _short(self, now: Now, e: Mapping[str, Any]) -> Json:
        p = e["plan"].body
        out: Json = {
            "id": e["experiment"], "state": e["state"], "error": e["error"], "at": e["plan"].at, "strategy": p["strategy"]["id"],
            "title": p["strategy"]["title"], "version": p["strategy"]["version"], "logic": p["strategy"]["logic"], "settings": len(p["variants"]),
            "dataset": p["dataset"], "broker": p["broker"], "sessions": p["sessions"], "software": p["software"]["code"],
        }  # fmt: skip
        if e["result"] is not None:
            b = e["result"].body
            told, old = judge_again(b, now)
            best, hind = b["in_hindsight"]["trades"], b["in_hindsight"]["days"]
            out |= {
                "verdict": told.verdict, "stage": told.stage, "summary": told.summary, "then": b["judgement"]["verdict"], "again": old,
                "other_charges": not same_charges(b, now),
                "passed": sum(c.passed for c in told.checks), "checks": len(told.checks), "tried": b["evidence"]["tried"],
                "before_bps": best.get("before_costs_bps"), "after_bps": best.get("expectancy_bps"), "slippage_bps": best.get("slippage_bps"),
                "charges_bps": best.get("charges_bps"), "trades": best["trades"], "a_year": hind["a_year"], "sharpe": hind["sharpe"],
                "largest_fall": hind["largest_fall"], "win_rate": best.get("win_rate"), "profit_factor": best.get("profit_factor"),
                "unseen": self._unseen(now, e["experiment"]),
            }  # fmt: skip
            if out["unseen"]:
                out |= {k: out["unseen"]["judgement"][k] for k in ("verdict", "stage", "summary")}
        return out

    @staticmethod
    def _unseen(now: Now, experiment: str) -> Json | None:
        """What days nobody had seen said about it: the newest answer of the locked year or a forward test."""
        for row in reversed(now.registry.chain.rows("holdout result", "forward result")):
            x = row.body["rules"].get(experiment)
            result = now.registry.result_of(experiment)
            if (
                x
                and x.get("judgement", {}).get("verdict") not in (None, REJECTED)
                and not _same_numbers(now.registry, experiment, row)
            ):
                continue  # what was confirmed then was about other numbers; a rejection stays
            if x and "judgement" in x and result is not None:
                told = as_it_stands(x["judgement"], points_now(result.body, now))
                return {**x, "judgement": told, "where": row.kind, "sessions": row.body["sessions"], "at": row.at,
                        "taken_out": row.body.get("taken_out", [])}  # fmt: skip
        return None

    def _others(self, name: str, may: Callable[[str], bool]) -> list[Json]:
        """Other tests that could be named together with this one."""
        near = [e for e in self.experiments() if e.get("stage") == "candidate" and e["id"] != name]
        return [{"id": e["id"], "title": e["title"]} for e in near if may(e["id"])]

    def experiment(self, name: str) -> Json:
        r = self.ws.read_registry()
        plan = r.plan_of(name) if r else None
        if r is None or plan is None:
            raise NotThere(f"there is no experiment {name}")
        try:
            result = r.result_of(name)
            p = plan.body
            out: Json = {
                "id": name, "plan": {**p, "at": plan.at, "row": plan.n, "hash": plan.hash}, **self._words(p), "result": None,
                "short": next(e for e in self.experiments() if e["id"] == name),
            }  # fmt: skip
            if result is None:
                return out
            b = result.body
            days = [d.isoformat() for d in self.ws.calendar.full_days(*(date.fromisoformat(x) for x in p["sessions"][:2]))]
            if len(days) != p["sessions"][2]:
                raise DataError("the calendar has changed since this experiment; run it again")
            now = self.ws.now(r)
            told, old = judge_again(b, now)
            kinds = [x.body for x in r.chain.rows("looked") if x.body["experiment"] == name]
            s, c = standing(now, name), forward.candidate(now, name)
            return out | {
                "result": {**{k: v for k, v in b.items() if k != "series"}, "at": result.at, "row": result.n, "hash": result.hash},
                "final_series": b["series"][b["final"]["id"]], "days": days, "now": told.plain(), "luck_now": asdict(luck_now(b, now)), "again": old,
                "kinds": kinds[-1]["kinds"] if kinds else None, "unseen": self._unseen(now, name),
                "locked_year": {"may": s.may, "why": s.why, "closest": s.closest, "related": s.related,
                                "together": self._others(name, lambda e: standing(now, e).may) if s.may else []},
                "future_days": {"may": c.may, "why": c.why,
                                "together": self._others(name, lambda e: forward.candidate(now, e).may) if c.may else []},
                "repeated": [{"at": x.at, "same": x.body["same"]} for x in r.chain.rows("repeated") if x.body["experiment"] == name],
                "thresholds": asdict(self.ws.thresholds), "file": self._manifest(p["dataset"]), "restarted": _restarted(r.chain),
            }  # fmt: skip
        finally:
            r.chain.close()

    def _words(self, plan: Mapping[str, Any]) -> Json:
        """The rule for people, from the text on record."""
        text = plan["strategy"]["text"]
        try:
            s = Strategy(text) if plan["strategy"]["id"] not in MODELS else None
        except RuleError as exc:
            return {"about": "", "words": [f"The text of this strategy cannot be read any more: {exc}"]}
        return {"about": "", "words": [text]} if s is None else {"about": " ".join(s.doc.about.split()), "words": s.in_words()}

    def _manifest(self, dataset: str) -> Json | None:
        try:
            m = self.ws.datasets.manifest(dataset)
        except DataError as exc:
            return {"id": dataset, "error": str(exc)}
        return {**{k: m[k] for k in ("id", "made", "first", "last", "sessions", "coverage", "stock_list_status", "left_out", "prices")},
                "stocks": sorted(m["stocks"])}  # fmt: skip

    def file(self, experiment: str, name: str) -> bytes:
        """A file with trades, if it is still the one that was written with the result."""
        r = self.ws.read_registry()
        result = r.result_of(experiment) if r else None
        if r:
            r.chain.close()
        if result is None or name not in result.body["files"]:
            raise NotThere(f"there is no file {name} for {experiment}")
        path = self.ws.place.results / experiment / name
        if not path.exists():
            raise NotThere(f"{name} was deleted; run the experiment again to get it back")
        if digest_file(path) != result.body["files"][name]:
            raise DataError(f"{name} is not the file that belongs to the result; it was changed")
        return path.read_bytes()

    def trades(self, experiment: str, which: str) -> Json:
        """Every trade in columns, and the account day by day before and after costs."""
        name = {"walk": "trades_walk_forward.csv", "best": "trades_best_in_hindsight.csv"}.get(which, "")
        rows = list(csv.DictReader(io.StringIO(self.file(experiment, name).decode("utf-8-sig"))))
        keep = ("date", "stock", "side", "shares", "entry time", "entry price", "exit time", "exit price", "reason", "result before costs",
                "slippage", "net", "net bps of value")  # fmt: skip
        by_day: dict[str, list[float]] = {}
        for t in rows:
            x = by_day.setdefault(t["date"], [0.0, 0.0])
            x[0] += float(t["result before costs"])
            x[1] += float(t["net"])
        return {
            "name": name, "columns": list(keep), "rows": [[t[k] for k in keep] for t in rows],
            "by_day": {d: [round(a, 2), round(b, 2)] for d, (a, b) in by_day.items()}, "capital": self.ws.plan.account.capital,
            "reasons": dict(Counter(t["reason"] for t in rows).most_common()), "sides": dict(Counter(t["side"] for t in rows)),
        }  # fmt: skip

    def compare(self, names: Sequence[str]) -> Json:
        r = self.ws.read_registry()
        if r is None or not 2 <= len(names) <= 6:
            raise NotThere("name two to six experiments")
        try:
            bodies = {}
            for n in names:
                row = r.result_of(n)
                if row is None:
                    raise NotThere(f"{n} has no result")
                bodies[n] = row.body
            same = len({b["calendar"] for b in bodies.values()}) == 1
            series = {n: b["series"][b["final"]["id"]] for n, b in bodies.items()}
            table = [e for e in self.experiments() if e["id"] in names]
            c: list[list[float | None]] = [[None] * len(names) for _ in names]
            if same:
                x = np.column_stack([np.asarray(series[n], float) for n in names])
                for a in range(len(names)):
                    for b in range(len(names)):
                        if x[:, a].std() > 0 and x[:, b].std() > 0:
                            c[a][b] = float(np.corrcoef(x[:, a], x[:, b])[0, 1])
            plan = r.plan_of(names[0])
            assert plan is not None
            first, last, n_days = plan.body["sessions"]
            days = [d.isoformat() for d in self.ws.calendar.full_days(date.fromisoformat(first), date.fromisoformat(last))]
            joint = [x.body for x in r.chain.rows("together") if sorted(x.body["experiments"]) == sorted(names)]
            return {"ids": list(names), "tests": sorted(table, key=lambda e: names.index(e["id"])), "series": series if same else {}, "same_days": same,
                    "days": days if len(days) == n_days else [], "correlation": c, "together": joint[-1]["result"] if joint else None}  # fmt: skip
        finally:
            r.chain.close()

    def costs(self, price: float, shares: int, side: str, broker: str) -> Json:
        """What one round trip costs today: every charge, the usual slippage, and the move that earns it back."""
        if not 1 <= price <= 200_000 or not 1 <= shares <= 1_000_000 or side not in ("buy", "sell short"):
            raise NotThere("a price from 1 to 2,00,000 rupees, 1 to 10,00,000 shares, and buy or sell short")
        rates = load_charges(self.ws.place.config, broker or self.ws.choices.broker)
        today, p, way = date.today(), round(price * 100), 1 if side == "buy" else -1
        day = rates.on(today)
        items, move = day.items(p * shares, p * shares), day.break_even(p, shares, way)
        usual = self._usual_slippage()
        return {
            "price": price, "shares": shares, "side": side, "value": p * shares / 100, "broker": rates.broker, "plan": rates.plan.title,
            "day": today.isoformat(), "charges": {k: v / 100 for k, v in zip(ITEMS, items, strict=True)}, "slippage": usual,
            "move": None if move is None else move / 100,
            "rates": [{"name": n, "from": e.start.isoformat(), "value": e.value, "status": e.status, "source": e.source,
                       "check_by": e.check_by.isoformat(), "note": e.note} for n, es in rates.rates.items() for e in es],
        }  # fmt: skip

    def _usual_slippage(self) -> Json | None:
        """Median slippage of an order by time of day, in hundredths of a percent, measured in the newest dataset."""
        newest = self.ws.newest_dataset()
        if newest is None:
            return None
        key = ("slippage", newest, digest(self.ws.fills))
        if key not in self._kept:
            b = self.ws.bench(newest)
            self._kept[key] = {"order": b.limits.per_stock, "by_time": describe_costs(b.costs(), b.t)}
        out: Json = self._kept[key]
        return out

    # --- strategies ------------------------------------------------------------------------------

    def strategies(self) -> Json:
        shelf = self.ws.shelf()
        return {
            "strategies": [{**describe(s), "own": k in shelf.own} for k, s in shelf.good.items()], "broken": shelf.broken,
            "fields": FIELDS,
            "functions": {k: {"takes": list(f.takes), "gives": f.gives, "about": f.about} for k, f in FUNCTIONS.items()},
        }  # fmt: skip

    # --- data and records ------------------------------------------------------------------------

    def data(self) -> Json:
        ws, sets = self.ws, []
        for m in ws.datasets.all():
            if "error" in m:
                sets.append(dict(m))
                continue
            problems = Counter((p["rule"], p["level"]) for p in m["problems"])
            sets.append({
                **{k: m[k] for k in ("id", "made", "first", "last", "sessions", "coverage", "stock_list_status", "left_out", "industries", "prices",
                                     "late_prices", "findings_on_later_days")},
                "stocks": m["stocks"], "problems": m["problems"], "problem_count": [[*k, n] for k, n in problems.items()], "contents": m["contents"],
            })  # fmt: skip
        h, known = ws.history, ws.world().actions
        files = []
        for sym, s in ws.universe.stocks.items():
            a = h.about(sym, 5)
            files.append({
                "symbol": sym, "name": s.name, "industry": s.industry, "member_from": _or_none(s.start, date.min), "member_to": _or_none(s.end, date.max),
                "events_checked": known.known(sym), "first": a.get("first"), "last": a.get("last"), "bars": a.get("rows"), "source": a.get("source"),
                "absent": a.get("absent", []), "short": a.get("short", []), "downloads": a.get("downloads", [])[-3:],
            })  # fmt: skip
        return {
            "datasets": sets,
            "files": files,
            "plan": asdict(ws.plan),
            "stock_list_status": ws.universe.status,
            "missing": ws.universe.missing,
        }

    def records(self) -> Json:
        """Every row of both records, newest first, in one line each. Kept until a row is added, because reading all takes a while."""
        with self._one:
            heads = tuple(_head(b) for b in (self.ws.read_registry(), self.ws.read_days()))
            key = ("records", heads, digest(self._settings()))
            if key not in self._kept:
                self._kept = {k: v for k, v in self._kept.items() if k[0] != "records"}
                self._kept[key] = self._records()
            return dict(self._kept[key])

    def _records(self) -> Json:
        out: Json = {"software": software(), "settings": self._settings(), "measured": self.measured(), "books": []}
        for title, book in (("Tests", self.ws.read_registry()), ("Days with pretend money", self.ws.read_days())):
            if book is None:
                out["books"].append({"title": title, "rows": 0, "lines": [], "restarted": []})
                continue
            rows = book.chain.rows()
            lines = [_line(x) for x in rows[-400:]][::-1]
            out["books"].append(
                {"title": title, "rows": len(rows), "head": rows[-1].hash, "lines": lines, "restarted": _restarted(book.chain)}
            )
            book.chain.close()
        return out

    def _settings(self) -> dict[str, str]:
        return {p.name: digest_text(p)[:16] for p in sorted(self.ws.place.config.glob("*.yaml"))}

    def measured(self) -> Json:
        """Results of the self-check and of the measured error rates, from this PC or, if it never ran here, as delivered."""
        out = {}
        for name in MEASURED:
            for folder in (self.ws.place.results, self.ws.place.root / "docs" / "measured"):
                if (folder / name).exists():
                    out[name.split(".")[0]] = json.loads((folder / name).read_text(encoding="utf-8"))
                    break
        return out

    # --- pretend money ---------------------------------------------------------------------------

    def journal(self) -> Json:
        d = self.ws.read_days()
        if d is None:
            return {"days": [], "accounts": [], "quality": None, "forward": None}
        try:
            closed, checked = d.closings(), {x.body["day"]: x.body for x in d.chain.rows("checked")}
            days: list[Json] = []
            for day in reversed(d.days()):
                row = closed.get(day)
                key = day.isoformat()
                days.append({
                    "day": key, "closed": row is not None, "note": row.body["note"] if row else "", "bars": row.body["bars_worked_out"] if row else None,
                    "accounts": {a["id"]: {"title": a["title"], "status": a["status"], "net": a["net"], "trades": len(a["trades"]), "capital": a["capital"]}
                                 for a in row.body["accounts"]} if row else {},
                    "checked": checked.get(key),
                })  # fmt: skip
            r = self.ws.read_registry()
            return {"days": days, "quality": quality(d, self.ws.calendar) if closed else None, "forward": self._forward(r)}
        finally:
            d.chain.close()

    def day(self, text: str) -> Json:
        try:
            day = date.fromisoformat(text)
        except ValueError:
            raise NotThere("this is not a date") from None
        d = self.ws.read_days()
        opened = d.opened(day) if d else None
        if d is None or opened is None:
            raise NotThere(f"the program did not follow {day}")
        try:
            closed = d.closed(day)
            return {
                "day": day.isoformat(), "opened": {k: v for k, v in opened.body.items() if k != "accounts"} | {"at": opened.at},
                "accounts": [{k: a[k] for k in ("id", "title", "status", "values")} for a in opened.body["accounts"]],
                "closed": closed.body if closed else None, "events": d.known(day),
                "steps": [{"bar": s.body["bar"], "seconds": s.body["seconds"], "late": len(s.body["late"])} for s in d.steps(day)],
            }  # fmt: skip
        finally:
            d.chain.close()

    def settings(self) -> Json:
        c, plans = self.ws.choices, self.ws.charges().plans
        return {
            "broker": c.broker, "follow": list(c.follow), "unknown": UNKNOWN,
            "brokers": [{"id": k, **asdict(p)} for k, p in plans.items()],
            "strategies": [{"id": k, "title": s.doc.title} for k, s in self.ws.shelf().good.items()], "account": asdict(self.ws.plan.account),
        }  # fmt: skip


def describe(s: Strategy) -> Json:
    d = s.doc
    return {
        "id": d.id, "title": d.title, "version": d.version, "family": d.family, "kind": d.kind, "about": " ".join(d.about.split()), "words": s.in_words(),
        "text": s.text, "logic": s.logic, "settings": len(s.variants()), "warm_up": s.warm_up(s.defaults),
        "params": [{"name": k, "value": p.value, "min": p.min, "max": p.max, "try": list(p.values), "about": p.about} for k, p in d.params.items()],
    }  # fmt: skip


def _or_none(d: date, never: date) -> str | None:
    return None if d == never else d.isoformat()


def _same_numbers(r: Registry, experiment: str, answer: Row) -> bool:
    """Whether the test still has the final setting and the daily results it had when unseen days were asked. A corrected program or
    another cost table can change them, and then the old confirmation is about something else."""
    begin = answer.n
    if answer.kind == "holdout result":
        opening = r.opening()
        begin = opening.n if opening else answer.n
    elif answer.kind == "forward result":
        begin = int(answer.body["plan"])
    rows = [q for q in r.chain.rows("result") if q.body["experiment"] == experiment]
    then = [q.body for q in rows if q.n < begin]
    if not then:
        return False
    a, b = then[-1], rows[-1].body
    return bool(a["final"]["id"] == b["final"]["id"] and a["series"][a["final"]["id"]] == b["series"][b["final"]["id"]])


def _restarted(c: Chain) -> list[str]:
    """When the second copy outside the folder was gone or not there yet. What was removed before that could not be noticed."""
    return [r.at for r in c.rows(COPY_GONE)]


def _head(book: Registry | Days | None) -> tuple[int, str]:
    if book is None:
        return 0, ""
    head = book.chain.head()
    book.chain.close()
    return head


def _line(r: Row) -> Json:
    """One row of a record as a short text."""
    b = r.body
    match r.kind:
        case "opened":
            text = b["name"]
        case "periods":
            text = f"development {b['development'][0]} to {b['development'][1]}, locked {b['holdout'][0]} to {b['holdout'][1]}"
        case "plan":
            text = f"{b['experiment']}: {b['strategy']['title']}, {len(b['variants'])} settings, prices {b['dataset']}"
        case "result":
            text = f"{b['experiment']}: {b['strategy']['title']}, {b['judgement']['verdict']}"
        case "failed":
            text = f"{b['experiment']}: {b['error']}"
        case "repeated":
            text = f"{b['experiment']}: {'the same numbers' if b['same'] else 'OTHER NUMBERS'}"
        case "looked":
            text = f"{b['experiment']}: results by kind of day were shown, {len(b['series'])} more tries"
        case "together":
            text = f"{', '.join(b['experiments'])} in one account"
        case "seen on holdout":
            text = ", ".join(b["strategies"])
        case "holdout opened":
            text = ", ".join(b["experiments"])
        case "forward planned":
            text = ", ".join(b["rules"])
        case "holdout result" | "forward result":
            text = ", ".join(
                f"{k}: {v['judgement']['verdict'] if 'judgement' in v else 'not valid'}" for k, v in b["rules"].items()
            )
        case "day opened":
            text = f"{b['day']}: {len(b['accounts'])} accounts, {len(b['stocks'])} shares"
        case "step":
            text = (
                f"{b['day']}, bar {b['bar'] + 1}: {sum(map(len, b['events'].values()))} events, {b['seconds']:g} s after the bar"
            )
        case "day closed":
            text = f"{b['day']}: " + ", ".join(f"{a['title']} {a['net']:+,.0f}" for a in b["accounts"])
        case "tried elsewhere":
            text = f"{b['tries']} settings were tried in {b['path']}; they count here too"
        case _ if r.kind == COPY_GONE:
            text = f"the second copy outside this folder was gone or never there; {b['rows_before']} rows existed before"
        case "checked":
            text = f"{b['day']}: worked out again from the final prices"
        case _:
            text = ""
    return {"n": r.n, "at": r.at, "kind": r.kind, "hash": r.hash[:16], "text": text}


def check_text(text: str) -> Json:
    """What a strategy text means, or why it is not accepted."""
    s = Strategy(text, "your text")
    if s.doc.id in shipped() or s.doc.id in MODELS:
        raise RuleError(f"the id {s.doc.id} belongs to a strategy of the program; choose another one")
    return describe(s)


def results_folder(ws: Workspace) -> Path:
    ws.place.results.mkdir(parents=True, exist_ok=True)
    return ws.place.results


__all__ = ["STEP", "NotThere", "Views", "check_text", "describe", "results_folder"]
