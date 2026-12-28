"""The test on days that nobody can have looked at, because they lie in the future.

At most three rules are named together, once in a calendar year, each with the setting that won on the development days. The plan
goes on record first. Then the next 250 full sessions count, whatever they bring, and after the last one all of them are tested once,
together, at 5% (Holm 1979). A session the program did not follow is a day without trades; if there are more than 25 of them, the
test says nothing. A look in between changes nothing, because there is no way to stop early.

Costs and limits are part of the plan, and a day followed under other ones counts as missed. A day that was followed counts,
also if the calendar calls it a holiday later. At the end the charges are worked out once more with
the rates that are known then, because a rate may have changed unnoticed during the year; as long as a rate waits to be checked, the
test cannot be ended.

For: rules that passed everything on the development days but cannot use the locked year, or were not confirmed there.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import numpy as np

from truthchecker.core.errors import TruthError
from truthchecker.core.sessions import Calendar
from truthchecker.evidence.blocks import blocks, holm, luck
from truthchecker.evidence.metrics import of_days
from truthchecker.live.record import Days
from truthchecker.live.today import FORWARD, Pretend
from truthchecker.records.chain import Row
from truthchecker.research.experiment import STEP, Now, judge_again
from truthchecker.research.holdout import standing
from truthchecker.research.judge import REJECTED, Evidence, Setting, Unseen, judge
from truthchecker.research.registry import Registry, stored
from truthchecker.rules.spec import Strategy
from truthchecker.trading.charges import Charges

MAY_MISS = 0.1  # part of the sessions the program may have slept through


class NotNow(TruthError):
    """A forward test that may not start or end yet."""


@dataclass(frozen=True)
class Candidate:
    experiment: str
    title: str
    may: bool
    why: str


def candidate(now: Now, experiment: str) -> Candidate:
    """Whether a rule may be named for the next forward test, and why not."""
    registry = now.registry
    r = registry.result_of(experiment)
    if r is None:
        return Candidate(experiment, "", False, "there is no finished experiment with this number")
    title = str(r.body["strategy"]["title"])

    def no(why: str) -> Candidate:
        return Candidate(experiment, title, False, why)

    if _plan(registry, experiment)["strategy"]["id"] in ("predictor", "trained"):
        return no("a trained model cannot be followed live yet")
    told, old = judge_again(r.body, now)
    if old:
        return no("program or rules have changed since; run the experiment again")
    if told.stage != "candidate":
        return no(told.summary)
    if told.open_points:
        return no("still open: " + "; ".join(told.open_points))
    if standing(now, experiment).may:
        return no("use the locked year first; it answers at once")
    logic = _plan(registry, experiment)["strategy"]["logic"]
    for row in registry.chain.rows("holdout result", "forward result"):
        for name, x in row.body["rules"].items():
            other = registry.plan_of(name)  # the same rule with another broker or other prices is still the same rule
            same = name == experiment or (other is not None and other.body["strategy"]["logic"] == logic)
            if same and x.get("judgement", {}).get("verdict") == REJECTED:  # there is none if too many days were missed
                return no("days it had not seen have rejected it already")
    return Candidate(experiment, title, True, "")


def begin(now: Now, experiments: Sequence[str], calendar: Calendar, terms: Mapping[str, Any]) -> Row:
    """Put the plan on record, with the costs and limits (`terms`) under which every day of it will be followed. The first session that
    counts is the first one after today."""
    registry, th, today, names = now.registry, now.th, now.today, sorted(set(experiments))
    if not 1 <= len(names) <= th.holdout.most_rules or len(names) != len(experiments):
        raise NotNow(f"name one to {th.holdout.most_rules} different experiments")
    if running(registry) is not None:
        raise NotNow("a forward test is running; the next one can start when it is over")
    if any(date.fromisoformat(r.body["planned_on"]).year == today.year for r in registry.chain.rows("forward planned")):
        raise NotNow(f"the forward test of {today.year} was used; the next one can start in {today.year + 1}")
    if (other := registry.planned_elsewhere(today.year)) is not None:
        raise NotNow(f"the forward test of {today.year} was used by the program in {other}")
    bad = [c for c in (candidate(now, e) for e in names) if not c.may]
    if bad:
        raise NotNow("; ".join(f"{c.title or c.experiment}: {c.why}" for c in bad))
    rules = {}
    for e in names:
        plan, final = _plan(registry, e), _result(registry, e)["final"]
        rules[e] = {**{k: plan["strategy"][k] for k in ("title", "logic", "text")}, "values": final["values"]}
    if len({r["logic"] for r in rules.values()}) != len(names):
        raise NotNow("the experiments must be about different strategies")
    days = calendar.full_days(today + timedelta(days=1), calendar.covers[1])[: th.forward.sessions]
    body = {"planned_on": today.isoformat(), "sessions": th.forward.sessions, "level": th.forward.level, "rules": rules,
            "may_miss": round(MAY_MISS * th.forward.sessions), "terms": dict(terms), "days": [d.isoformat() for d in days]}  # fmt: skip
    return registry.plan_ahead(body)


def running(registry: Registry) -> Row | None:
    """The plan without a result, if there is one."""
    done = {r.body["plan"] for r in registry.chain.rows("forward result")}
    return next((r for r in registry.chain.rows("forward planned") if r.n not in done), None)


def accounts(registry: Registry) -> list[Pretend]:
    """The pretend accounts of the running test, exactly as planned."""
    row = running(registry)
    if row is None:
        return []
    return [Pretend(e, r["title"], FORWARD, Strategy(r["text"]), r["values"]) for e, r in row.body["rules"].items()]


def sessions(plan: Row, calendar: Calendar, days: Days) -> tuple[date, ...]:
    """The sessions that count, as far as the calendar knows them, and every day that was followed."""
    first = date.fromisoformat(plan.body["planned_on"]) + timedelta(days=1)
    followed = {d for d in days.closings() if d >= first}
    return tuple(sorted(followed.union(calendar.full_days(first, calendar.covers[1])))[: plan.body["sessions"]])


def progress(plan: Row, days: Days, calendar: Calendar, today: date) -> dict[str, Any]:
    """How far the test is, without any result."""
    whole = sessions(plan, calendar, days)
    past = [d for d in whole if d < today]
    opened = days.openings()
    seen = {d for d in days.closings().keys() & set(past) if _as_planned(opened[d].body, plan)}
    return {"plan": plan.n, "planned_on": plan.body["planned_on"], "sessions": plan.body["sessions"], "past": len(past), "followed": len(seen),
            "missed": len(past) - len(seen), "may_miss": plan.body["may_miss"], "ends": whole[-1].isoformat() if len(whole) == plan.body["sessions"] else None,
            "rules": [{"experiment": e, "title": r["title"]} for e, r in plan.body["rules"].items()]}  # fmt: skip


def finish(now: Now, days: Days, calendar: Calendar) -> dict[str, Any]:
    """The one test, after the last session. Returns the body of the result row."""
    registry, th, today, plan = now.registry, now.th, now.today, running(now.registry)
    if plan is None:
        raise NotNow("no forward test is running")
    whole = sessions(plan, calendar, days)
    if len(whole) < plan.body["sessions"] or whole[-1] >= today:
        raise NotNow(f"the test ends after {plan.body['sessions']} sessions; {sum(d < today for d in whole)} are over")
    if now.charges.broker != (broker := plan.body["terms"]["broker"]):
        raise NotNow(f"the test was planned with the charges of {broker}; name this broker in the settings to end it")
    if waits := now.charges.open_points(today, today):
        raise NotNow("all days are safe on record, but the test can only be ended when this is settled: " + "; ".join(waits))
    capital = float(plan.body["terms"]["limits"]["capital"])
    opened = {d: r.body for d, r in days.openings().items() if d in whole}
    closed = {d: r.body for d, r in days.closings().items() if d in whole and _as_planned(opened[d], plan)}
    missed, planned = len(whole) - len(closed), {date.fromisoformat(d) for d in plan.body["days"]}
    out: dict[str, Any] = {"plan": plan.n, "sessions": [whole[0].isoformat(), whole[-1].isoformat(), len(whole)], "missed": missed,
                           "valid": missed <= plan.body["may_miss"], "taken_out": sorted(d.isoformat() for d in planned.difference(whole) if d < whole[-1]),
                           "live_versions": sorted({str(b["software"].get("live", "")) for b in opened.values()}), "rules": {}}  # fmt: skip
    names = list(plan.body["rules"])
    runs: dict[str, dict[str, Any]] = {}
    for e in names:
        rows = [next((a for a in closed[d]["accounts"] if a["id"] == e), None) if d in closed else None for d in whole]
        trades: list[list[dict[str, Any]]] = [a["trades"] if a else [] for a in rows]
        net = np.array([sum(_net(t, now.charges, d) for t in ts) for d, ts in zip(whole, trades, strict=True)]) / capital
        value = np.array([sum(t["entry"] * t["shares"] for t in ts) for ts in trades]) / capital
        slip = np.array([sum(t["slippage"] for t in ts) for ts in trades]) / capital
        x, t = np.asarray(stored(net), float) * STEP, th.test
        runs[e] = {
            "series": stored(net), "luck": luck(x, None, 0, t.block_days, t.draws, t.seed).alone,
            "upper": float(blocks(x, t.block_days).bound(0.975)[0]), "needed": th.smallest_edge_bps / 1e4 * float(value.mean()),
            "dear": float((net - (th.stress_slippage - 1) * slip).sum()), "days": of_days(x), "trades": sum(map(len, trades)),
        }  # fmt: skip
    if out["valid"]:
        passes = holm([runs[e]["luck"] for e in names], plan.body["level"])
        for e, ok in zip(names, passes, strict=True):
            body, r = _result(registry, e), runs[e]
            raw, n = body["evidence"], len(body["walk_series"])
            evidence = Evidence(**{**raw, "settings": tuple(Setting(**k) for k in raw["settings"])})
            both = (evidence.stress_mean * n + r["dear"]) / (n + len(whole))
            unseen = Unseen(r["luck"], ok, r["upper"], r["needed"], both)
            verdict = judge(evidence, (), th, unseen, f"the {len(whole)} sessions from {whole[0]} to {whole[-1]}")
            r |= {"passes": ok, "stress_mean": both, "judgement": verdict.plain()}
    out["rules"] = runs
    return registry.chain.append("forward result", out).body


def _as_planned(opened: Mapping[str, Any], plan: Row) -> bool:
    """Whether a day was followed with every rule of the plan and with its costs and limits."""
    followed = {a["id"] for a in opened["accounts"] if a["status"] == FORWARD}
    return bool(opened["terms"] == plan.body["terms"] and followed.issuperset(plan.body["rules"]))


def _net(trade: Mapping[str, Any], charges: Charges, day: date) -> float:
    """Result of a trade on record in rupees, with the charges as they are known now."""
    first, last = (round(float(trade[k]) * 100) * int(trade["shares"]) for k in ("entry", "exit"))
    bought, sold = (first, last) if trade["side"] == "buy" else (last, first)
    return (sold - bought - charges.on(day).total(bought, sold)) / 100


def _plan(registry: Registry, experiment: str) -> dict[str, Any]:
    r = registry.plan_of(experiment)
    if r is None:
        raise NotNow(f"{experiment} is not on record")
    return r.body


def _result(registry: Registry, experiment: str) -> dict[str, Any]:
    r = registry.result_of(experiment)
    if r is None:
        raise NotNow(f"{experiment} has no result")
    return r.body


__all__ = ["Candidate", "NotNow", "accounts", "begin", "candidate", "finish", "progress", "running", "sessions"]
