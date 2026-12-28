"""Days with pretend money, run through the real loop with a clock and a price service that only exist in the test."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from truthchecker.core.actions import Actions
from truthchecker.core.errors import DataError
from truthchecker.core.sessions import SLOTS, Calendar
from truthchecker.core.settings import show_clock
from truthchecker.core.ticks import load_ticks
from truthchecker.core.universe import Universe
from truthchecker.data.history import History
from truthchecker.data.markets import as_raw, invent, minutes_of
from truthchecker.data.raw import Raw
from truthchecker.data.tables import Tables, five_from_one
from truthchecker.live import runner as runner_module
from truthchecker.live.practice import PracticeClock, PracticeExchange, practice_market
from truthchecker.live.quality import quality
from truthchecker.live.record import Days
from truthchecker.live.runner import Board, Clock, Runner
from truthchecker.live.seen import Seen
from truthchecker.live.today import OBSERVATION, SLOW, Pretend, World, day_tables, decisions, step
from truthchecker.rules.series import TableSeries
from truthchecker.rules.spec import Strategy, shipped
from truthchecker.trading.charges import load_charges
from truthchecker.trading.engine import Limits, run
from truthchecker.trading.fills import load_fills, measure

RULES = ("opening_breakout", "ema_trend", "volume_breakout")


class Time(PracticeClock):
    """The practice clock, with things that happen at a set time."""

    def __init__(self, start: datetime):
        super().__init__(start)
        self.at: list[tuple[datetime, Callable[[], None]]] = []

    def sleep(self, seconds: float) -> None:
        super().sleep(seconds)
        for when, do in list(self.at):
            if self.t >= when:
                self.at.remove((when, do))
                do()


class Exchange(PracticeExchange):
    """The practice exchange, with bad days."""

    def __init__(self, t: Tables, clock: Time):
        super().__init__(t, clock)
        self.asked = 0
        self.down: Callable[[str, datetime], bool] = lambda s, now: False

    def today(self, symbol: str, minutes: int = 1) -> Raw:
        self.asked += 1
        if self.down(symbol, self.clock.now()):
            raise DataError("no answer")
        return super().today(symbol, minutes)


@pytest.fixture(scope="module")
def market(calendar: Calendar) -> Tables:
    days = tuple(calendar.full_days(date(2026, 1, 5), date(2026, 12, 28)))
    t = invent(days, 6, seed=12, bar_bps=22)
    return replace(t, step=np.full(t.fault.shape, 0.05))


@pytest.fixture
def world(market: Tables, calendar: Calendar, config: Path) -> World:
    s = market.symbols
    industry = dict(zip(s, market.industry, strict=True))
    universe = Universe.always(s, "x")
    universe = replace(universe, stocks={k: replace(v, industry=industry[k]) for k, v in universe.stocks.items()})
    limits = Limits(500_000, 50_000, 200_000, 500_000, 10, 40, 10_000)
    return World(calendar, universe, Actions.none(list(s)), load_ticks(config / "ticks.yaml"), load_charges(config, "zerodha"),
                 load_fills(config / "fills.yaml"), limits, 69, 20261227)  # fmt: skip


def accounts() -> list[Pretend]:
    return [Pretend(k, shipped()[k].doc.title, OBSERVATION, shipped()[k], shipped()[k].defaults) for k in RULES]


def runner(market: Tables, world: World, folder: Path, start: datetime) -> tuple[Runner, Exchange, Time]:
    clock = Time(start)
    x = Exchange(market, clock)
    days = Days(folder / "days.db", folder / "copy.json", demo=True)
    return (
        Runner(world, History(folder / "history", world.calendar), x, days, folder, accounts(), market.symbols, clock, Board()),
        x,
        clock,
    )


DAY = date(2026, 12, 28)
MORNING = datetime(2026, 12, 28, 8, 40)


def at(hour: int, minute: int, second: int = 0) -> datetime:
    return datetime(2026, 12, 28, hour, minute, second)


def plain(trades: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    return [
        (t["stock"], t["side"], t["shares"], t["from"], t["to"], round(t["entry"], 2), round(t["exit"], 2), t["reason"], t["net"])
        for t in trades
    ]


def research(market: Tables, world: World, name: str, history: History) -> list[tuple[Any, ...]]:
    """The same rule on the same day in one go, the way experiments do it."""
    from truthchecker.live.today import picture
    from truthchecker.live.today import step as work

    first = DAY - timedelta(days=200)
    raws = {s: as_raw(market, s).between(first, DAY - timedelta(days=1)) for s in market.symbols}
    t = day_tables(world, raws, {s: minutes_of(market, s, len(market.days) - 1) for s in market.symbols}, first, DAY)
    s = shipped()[name]
    allowed = np.zeros(t.fault.shape, bool)
    allowed[:, -1] = True
    signals, _ = s.signals(TableSeries(t), None, allowed)
    r = run(t, signals, measure(t, world.fills, 50_000), world.charges, world.limits, 69, world.seed)
    a = next(k for k in accounts() if k.id == name)
    yes = np.ones((len(t.symbols), SLOTS), bool)
    state = work(world, t, [a], yes, ~yes[0], SLOTS)[name]
    assert [x.net for x in state.session.trades] == [x.net for x in r.trades]
    return plain(picture(t, a, state, SLOTS, 1.0)["trades"])


def test_a_whole_day_equals_research(market: Tables, world: World, tmp_path: Path):
    r, x, _ = runner(market, world, tmp_path, MORNING)
    assert r.run_day(DAY) == "closed for today"
    closed = r.days.closed(DAY)
    assert closed is not None and closed.body["bars_worked_out"] == SLOTS
    assert closed.body["bars_complete"] == SLOTS  # also the last one, after which no later minute comes
    total = 0
    for a in closed.body["accounts"]:
        assert plain(a["trades"]) == research(market, world, a["id"], r.history), a["id"]
        total += len(a["trades"])
    assert total >= 5
    known = r.days.known(DAY)
    for a in closed.body["accounts"]:  # every trade was announced while the day was running
        kinds = [e["what"] for e in known.get(a["id"], [])]
        assert kinds.count("filled") == len(a["trades"]) == kinds.count("closed")
    assert r.board.read()["status"] == "closed for today" and x.asked < 6 * SLOTS * 3
    r.days.chain.verify()


def same_but_for_what_nobody_noticed(full: list[tuple[Any, ...]], cut: list[tuple[Any, ...]], back: str) -> int:
    """The same entries, and the same exits, except for exit conditions that were met while the program was off: they are noticed when
    it is back, unless stop or target came first."""
    unnoticed = 0
    assert [t[:4] + t[5:6] for t in full] == [t[:4] + t[5:6] for t in cut]
    for x, y in zip(full, cut, strict=True):
        if x[7] == "condition" and "11:05" < x[4] <= back:
            assert (y[7] in ("stop", "target") and y[4] > x[4]) or y[4] >= back
            unnoticed += 1
        else:
            assert x == y
    return unnoticed


def test_a_restart_changes_nothing_but_the_missed_bars(market: Tables, world: World, tmp_path: Path):
    """Power cut from 11:02 to 12:14. Positions go on, and what the rules would have done meanwhile is counted as missed."""
    whole, _, _ = runner(market, world, tmp_path / "a", MORNING)
    whole.run_day(DAY)
    r, _, clock = runner(market, world, tmp_path / "b", MORNING)
    clock.at.append((at(11, 2), r.stop.set))
    assert r.run_day(DAY) == "stopped"
    r.days.chain.close()
    r2, _, _ = runner(market, world, tmp_path / "b", at(12, 14))
    assert r2.run_day(DAY) == "closed for today"
    bars = [s.body["bar"] for s in r2.days.steps(DAY)]
    assert bars == [*range(21), *range(35, SLOTS)]
    a, b = (z.days.closed(DAY) for z in (whole, r2))
    assert a is not None and b is not None
    late = 0
    for full, cut in zip(a.body["accounts"], b.body["accounts"], strict=True):
        early = [[t for t in plain(x["trades"]) if t[3] <= "11:00"] for x in (full, cut)]
        late += same_but_for_what_nobody_noticed(early[0], early[1], "12:15")
        assert not [t for t in plain(cut["trades"]) if "11:05" <= t[3] <= "12:10"]
        gone = sum("11:05" <= t[3] <= "12:10" for t in plain(full["trades"]))
        assert cut["refused"].get("the program was not running", 0) >= gone
    assert late > 0


def test_a_slow_service_means_no_trade(market: Tables, world: World, tmp_path: Path):
    """One share comes 50 seconds late all day, and the whole service is two minutes behind in the afternoon."""
    r, x, _ = runner(market, world, tmp_path, MORNING)
    slow = market.symbols[2]
    x.down = lambda s, now: s == slow and now.second < 58
    r.run_day(DAY)
    closed = r.days.closed(DAY)
    assert closed is not None
    assert not [t for a in closed.body["accounts"] for t in a["trades"] if t["stock"] == slow]
    assert all(s.body["late"] == [slow] for s in r.days.steps(DAY)[:-1])
    assert all(s.body["seconds"] <= SLOW for s in r.days.steps(DAY))


FOLLOW = """schema: 1
id: follow_market
version: 1
title: Follow the market
family: own
kind: momentum
about: Buys when the market turns up.
entry:
  from: "09:40"
  until: "14:00"
  long: market_move > 0.02 and close > prev(high, 1) and close > vwap
  short: market_move < -0.02 and close < prev(low, 1) and close < vwap
  per_day: 5
exit:
  long: {when: close < vwap}
  short: {when: close > vwap}
  stop_distance: close * 0.004
  target_distance: close * 0.008
"""


def followed(market: Tables, world: World, folder: Path, late: frozenset[tuple[str, int]], blocked: Sequence[str] = ()) -> Runner:
    """A day on which some shares come one bar late, and others have no earlier prices."""
    r, x, _ = runner(market, world, folder, MORNING)
    rule = Strategy(FOLLOW)
    r.planned = (Pretend("follow_market", "", OBSERVATION, rule, rule.defaults), *r.planned)
    x.down = lambda s, now: (s, (now.hour * 60 + now.minute - 555) // 5 - 1) in late
    whole = x.history

    def history(s: str, first: date, last: date, minutes: int) -> Any:
        if s in blocked:
            raise DataError("no answer")
        return whole(s, first, last, minutes)

    x.history = history  # type: ignore[method-assign]
    assert r.run_day(DAY) == "closed for today"
    return r


def told_and_kept(r: Runner) -> tuple[set[tuple[str, str, str]], set[tuple[str, str, str]]]:
    """Fills told while the day was running, and those in its result: (account, share, time)."""
    closed = r.days.closed(DAY)
    assert closed is not None and not closed.body["note"]
    told = {
        (k, e["stock"], show_clock(555 + 5 * e["bar"])) for k, v in r.days.known(DAY).items() for e in v if e["what"] == "filled"
    }
    return told, {(a["id"], t["stock"], t["from"]) for a in closed.body["accounts"] for t in a["trades"]}


@pytest.mark.parametrize("daily_loss", [10_000, 250])
def test_prices_that_come_late_change_nothing_that_was_decided(market: Tables, world: World, tmp_path: Path, daily_loss: int):
    """In every fourth bar two of six shares come late. Afterwards the averages over all shares, the money that is free and the loss of
    the day look different. The orders that were sent stay, and none is added."""
    rng = np.random.default_rng(3)
    late = frozenset(
        (str(s), b) for b in range(3, 69) if rng.random() < 0.25 for s in rng.choice(market.symbols, 2, replace=False)
    )
    r = followed(market, replace(world, limits=replace(world.limits, daily_loss=daily_loss, max_positions=2)), tmp_path, late)
    steps = r.days.steps(DAY)
    assert sum(bool(s.body["late"]) for s in steps[:-1]) == len({b for _, b in late}) > 10
    for s in steps:
        for v in s.body["events"].values():
            for e in v:
                assert e["bar"] == s.body["bar"] or (
                    e["what"] not in ("order", "refused", "stopped") and any(k[0] == e["stock"] for k in late)
                )
    told, kept = told_and_kept(r)
    assert told == kept and len(kept) >= 5
    # An order whose bar has not come keeps its money and its place, and nobody says that it was not filled.
    known = r.days.known(DAY)
    for v in known.values():
        unfilled = {(e["bar"], e["stock"]) for e in v if e["what"] == "unfilled"}
        assert not unfilled & {(e["bar"], e["stock"]) for e in v if e["what"] == "filled"}
    closed = r.days.closed(DAY)
    assert closed is not None
    for a in closed.body["accounts"]:
        spans = [(t["from"], t["to"], t["entry"] * t["shares"]) for t in a["trades"]]
        for begin, _, _ in spans:
            open_ = [x for f, u, x in spans if f <= begin < u]
            assert len(open_) <= 2 and sum(open_) <= r.world.limits.capital
    stopped = [e for v in r.days.known(DAY).values() for e in v if e["what"] == "stopped"]
    assert bool(stopped) == (daily_loss == 250)


def test_the_daily_loss_counts_from_when_it_was_noticed(market: Tables, world: World):
    """A price that comes late shows that the loss was reached two bars earlier. The orders of those two bars were sent all the same."""
    w = replace(world, limits=replace(world.limits, daily_loss=250, max_positions=2))
    rule, minutes = Strategy(FOLLOW), {s: minutes_of(market, s, len(market.days) - 1) for s in market.symbols}
    t = day_tables(w, {s: as_raw(market, s) for s in market.symbols}, minutes, DAY - timedelta(days=200), DAY)
    a, always, never = (
        Pretend("f", "", OBSERVATION, rule, rule.defaults),
        np.ones((len(t.symbols), SLOTS), bool),
        np.zeros(SLOTS, bool),
    )
    first = step(w, t, [a], always, never, SLOTS)["f"].events
    [bar] = [e["bar"] for e in first if e["what"] == "stopped"]
    told = [{**e, "bar": bar + 2} if e["what"] == "stopped" else e for e in first]
    again = step(w, t, [a], always, never, SLOTS, decided={"f": decisions(told, t.symbols, SLOTS)})["f"].events
    assert [e["bar"] for e in again if e["what"] == "stopped"] == [bar + 2]
    unnoticed = step(w, t, [a], always, never, SLOTS, decided={"f": decisions([], t.symbols, SLOTS)})["f"].events
    assert not [e for e in unnoticed if e["what"] in ("stopped", "order")]


def test_a_blocked_share_stays_out_of_the_whole_day(market: Tables, world: World, tmp_path: Path):
    """Its price of today is there after the close, but nobody has used it while the day was running."""
    out = market.symbols[1]
    r = followed(market, world, tmp_path, frozenset(), (out,))
    opened = r.days.opened(DAY)
    assert opened is not None and set(opened.body["blocked"]) == {out}
    told, kept = told_and_kept(r)
    assert told == kept and len(kept) >= 5 and out not in {s for _, s, _ in kept}
    r.check_past_days(date(2026, 12, 29))
    row = r.days.chain.rows("checked")[0].body
    assert row["as_recorded"] == row["from_final_prices"]


def test_a_step_that_took_too_long_decides_nothing(market: Tables, world: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """All prices are there at once, but the PC needs a minute to work out every step."""
    r, _, clock = runner(market, world, tmp_path, MORNING)
    work = r._work

    def slow(*a: Any) -> Any:
        clock.sleep(60)
        return work(*a)

    monkeypatch.setattr(r, "_work", slow)
    r.run_day(DAY)
    assert {s.body["seconds"] > SLOW for s in r.days.steps(DAY)} == {True}
    assert not [e for v in r.days.known(DAY).values() for e in v if e["what"] in ("order", "filled")]
    closed = r.days.closed(DAY)
    assert closed is not None
    refused = [why for a in closed.body["accounts"] for why in a["refused"]]
    assert "the price came too late" in refused and "it only showed later" not in refused


def test_the_settings_of_the_morning_count_all_day(market: Tables, world: World, tmp_path: Path):
    """Closed at 11:02, smaller orders and dearer fills are set, started again: the day goes on as it began."""
    whole, _, _ = runner(market, world, tmp_path / "a", MORNING)
    whole.run_day(DAY)
    r, _, clock = runner(market, world, tmp_path / "b", MORNING)
    clock.at.append((at(11, 2), r.stop.set))
    r.run_day(DAY)
    r.days.chain.close()
    other = replace(world, limits=replace(world.limits, per_stock=20_000), fills=replace(world.fills, market_factor=5.0),
                    charges=world.charges.of("kotakneo"))  # fmt: skip
    r2, _, _ = runner(market, other, tmp_path / "b", at(11, 3))
    assert r2.run_day(DAY) == "closed for today"
    a, b = (z.days.closed(DAY) for z in (whole, r2))
    assert a is not None and b is not None and a.body["accounts"] == b.body["accounts"] and not b.body["note"]
    assert r2.check_past_days(date(2026, 12, 29)) == [DAY]
    row = r2.days.chain.rows("checked")[0].body
    assert row["as_recorded"] == row["from_final_prices"]


def test_no_prices_at_all_is_said_and_survived(market: Tables, world: World, tmp_path: Path):
    r, x, _ = runner(market, world, tmp_path, MORNING)
    x.down = lambda s, now: at(10, 0) <= now <= at(11, 0)
    seen: list[str] = []
    real = r.board.show

    def show(**k: Any) -> None:
        seen.extend(k.get("problems", []))
        real(**k)

    r.board.show = show  # type: ignore[method-assign]
    assert r.run_day(DAY) == "closed for today"
    assert any("came too late" in s for s in seen)
    entries = [e for v in r.days.known(DAY).values() for e in v if e["what"] == "order" and 9 <= e["bar"] < 20]
    assert not entries


def test_corrected_prices_change_the_check_not_the_record(market: Tables, world: World, tmp_path: Path):
    r, x, clock = runner(market, world, tmp_path, MORNING)
    r.run_day(DAY)
    before = r.days.closed(DAY)
    clock.t = datetime(2026, 12, 29, 8, 40)
    first = market.symbols[0]
    raw = x.minutes(first, DAY)
    x._minutes[first, DAY] = replace(
        raw, **{k: np.round(raw.column(k) * 1.01 / 0.05) * 0.05 for k in ("open", "high", "low", "close")}
    )
    assert r.check_past_days(date(2026, 12, 29)) == [DAY] and r.check_past_days(date(2026, 12, 29)) == []
    row = r.days.chain.rows("checked")[0].body
    assert set(row["as_recorded"]) == set(RULES) == set(row["from_final_prices"]) and row["stocks_with_final_prices"] == 6
    after = r.days.closed(DAY)
    assert before is not None and after is not None and before.body == after.body


def test_the_check_of_an_undisturbed_day_finds_no_difference(market: Tables, world: World, tmp_path: Path):
    r, _, _ = runner(market, world, tmp_path, MORNING)
    r.run_day(DAY)
    r.check_past_days(date(2026, 12, 29))
    row = r.days.chain.rows("checked")[0].body
    assert row["as_recorded"] == row["from_final_prices"]


def test_days_without_ordinary_trading_are_left_alone(market: Tables, world: World, tmp_path: Path):
    r, x, _ = runner(market, world, tmp_path, MORNING)
    assert r.run_day(date(2026, 12, 27)) == "weekend" and r.run_day(date(2026, 12, 25)) == "Christmas"
    assert "Muhurat" in r.run_day(date(2026, 11, 8))  # a Sunday evening session of one hour
    assert x.asked == 0 and not r.days.days()


def test_a_closing_auction_ends_the_day_earlier(world: World, market: Tables, tmp_path: Path):
    """From August to early December 2026 ordinary trading ended at 15:15. The three bars after it are not waited for."""
    day = date(2026, 11, 20)
    cut = market.span(0, market.days.index(day) + 1)
    r, _, _ = runner(cut, world, tmp_path, datetime(2026, 11, 20, 8, 40))
    assert r.run_day(day) == "closed for today"
    assert [s.body["bar"] for s in r.days.steps(day)] == list(range(72))


def test_a_day_that_broke_off_is_finished_later(market: Tables, world: World, tmp_path: Path):
    """The PC is switched off at 11:02 and started again the next morning. What was open goes on to its end, nothing new starts."""
    whole, _, _ = runner(market, world, tmp_path / "a", MORNING)
    whole.run_day(DAY)
    r, _, clock = runner(market, world, tmp_path / "b", MORNING)
    clock.at.append((at(11, 2), r.stop.set))
    assert r.run_day(DAY) == "stopped" and r.days.closed(DAY) is None
    r.days.chain.close()
    r2, _, _ = runner(market, world, tmp_path / "b", datetime(2026, 12, 29, 8, 40))
    assert r2.finish_broken_days(DAY) == []  # not on the day itself
    assert r2.finish_broken_days(date(2026, 12, 29)) == [DAY] and r2.finish_broken_days(date(2026, 12, 29)) == []
    a, b = (z.days.closed(DAY) for z in (whole, r2))
    assert a is not None and b is not None and b.body["note"] == "broke off after bar 21 of 75" and not a.body["note"]
    some = late = 0
    for full, cut in zip(a.body["accounts"], b.body["accounts"], strict=True):
        early = [t for t in plain(full["trades"]) if t[3] <= "11:00"]
        late += same_but_for_what_nobody_noticed(early, plain(cut["trades"]), "15:00")
        some += len(cut["trades"])
    assert some > late > 0
    q = quality(r2.days, world.calendar)
    assert (q["days"], q["broke_off"], q["bars_possible"], q["bars_followed"]) == (1, 1, 75, 21)
    # The new day has its own accounts, not those of the day that was finished: a forward test may have been planned in between.
    r2.planned = r2.planned[:1]
    r2.run_day(date(2026, 12, 29))
    opened = r2.days.opened(date(2026, 12, 29))
    assert opened is not None and [x["id"] for x in opened.body["accounts"]] == [r2.planned[0].id]


def test_after_a_restart_the_measurements_of_the_morning_count(market: Tables, world: World, tmp_path: Path):
    """The service rewrites yesterday in the middle of the day. Nothing is downloaded again, and a file changed by hand is named."""
    r, _, clock = runner(market, world, tmp_path, MORNING)
    clock.at.append((at(12, 1), r.stop.set))
    r.run_day(DAY)
    r.days.chain.close()
    r2, x2, _ = runner(market, world, tmp_path, at(12, 2))
    x2.t = replace(market, close=np.round(market.close * 1.02, 2), high=np.round(market.high * 1.02, 2))
    s = market.symbols[0]
    before = r2.history.have(s, 5)
    r2.accounts = r2.accounts[:1]  # settings changed meanwhile: the accounts of the morning go on
    assert r2.run_day(DAY) == "closed for today"
    after, closed = r2.history.have(s, 5), r2.days.closed(DAY)
    assert before is not None and after is not None and before.fingerprint() == after.fingerprint()
    assert closed is not None and not closed.body["note"] and [a["id"] for a in closed.body["accounts"]] == list(RULES)


def test_what_the_minute_between_signal_and_order_cost(market: Tables, world: World, tmp_path: Path):
    r, _, _ = runner(market, world, tmp_path, MORNING)
    r.run_day(DAY)
    q = quality(r.days, world.calendar)
    closed = r.days.closed(DAY)
    assert closed is not None
    d, moved = len(market.days) - 1, {}
    for a in closed.body["accounts"]:
        for t in a["trades"]:
            i, b = market.stock(t["stock"]), (int(t["from"][:2]) * 60 + int(t["from"][3:]) - 555) // 5
            way = 1 if t["side"] == "buy" else -1
            assert market.late is not None
            moved[t["stock"], t["side"], b] = (market.late.open[i, d, b] / market.open[i, d, b] - 1) * way * 1e4
    assert q["entries"] == len(moved) and q["delay_bps"] == pytest.approx(np.mean(list(moved.values())))
    assert 0.5 < q["delay_assumed_bps"] < 10 and q["bars_followed"] == q["bars_possible"] == 75


def test_a_practice_day_runs_by_itself(world: World, tmp_path: Path):
    slept: list[float] = []
    invented, t = practice_market(world, DAY, stocks=5)
    clock = PracticeClock(MORNING, speed=600, sleep=slept.append)
    days = Days(tmp_path / "days.db", demo=True)
    r = Runner(
        invented,
        History(tmp_path / "h", world.calendar),
        PracticeExchange(t, clock),
        days,
        tmp_path,
        accounts(),
        t.symbols,
        clock,
    )
    assert r.run_day(DAY) == "closed for today" and 30 < sum(slept) < 60
    assert t.symbols[0].startswith("FAKE") and len(t.days) > 130


class Finished(Exchange):
    """Like the real service: a minute is only told when it is over, and some seconds later."""

    late = 10.0

    def today(self, symbol: str, minutes: int = 1) -> Raw:
        told = self.clock.now() - timedelta(seconds=self.late)
        whole = self.minutes(symbol, told.date())
        return whole.take(whole.minute < told.hour * 60 + told.minute)


@pytest.mark.parametrize("late", [0.0, 10.0, 25.0])
def test_a_service_that_only_tells_finished_minutes(market: Tables, world: World, tmp_path: Path, late: float):
    """Users of Upstox report that the running minute is left out and that a finished one comes up to 20 seconds later."""
    r, _, clock = runner(market, world, tmp_path, MORNING)
    x = Finished(market, clock)
    x.late, r.source = late, x
    assert r.run_day(DAY) == "closed for today"
    assert not any(row.body["late"] for row in r.days.steps(DAY))
    closed = r.days.closed(DAY)
    assert closed is not None
    for a in closed.body["accounts"]:
        assert plain(a["trades"]) == research(market, world, a["id"], r.history)


def test_the_newest_minute_counts_once_it_is_over_and_stays_the_same(market: Tables, tmp_path: Path):
    s = market.symbols[0]
    whole = minutes_of(market, s, len(market.days) - 1)
    five = whole.take(slice(0, 5))
    guess = replace(five, close=np.r_[five.close[:4], five.close[4] + 1], high=five.high + 1)
    seen = Seen(tmp_path, DAY, market.symbols)
    seen.add(s, guess, running=4)
    seen.add(s, guess, running=4)
    assert seen.complete()[0] == 0  # by the clock this minute is still running
    seen.add(s, guess, running=5)
    seen.add(s, five, running=5)
    assert seen.complete()[0] == 0  # over, but it has just changed
    seen.add(s, five, running=5)
    assert seen.complete()[0] == 1
    np.testing.assert_array_equal(seen.raw(s).close, whole.close[:5])


# --- prices as first seen --------------------------------------------------------------------------------------------


def test_first_seen_prices_stay(market: Tables, tmp_path: Path):
    s = market.symbols[0]
    whole = minutes_of(market, s, len(market.days) - 1)
    seen = Seen(tmp_path, DAY, market.symbols)
    seen.add(s, whole.take(slice(0, 8)))
    assert seen.complete()[0] == 1 and len(seen.raw(s)) == 5  # the eighth minute may still be running, and half a bar is no bar
    changed = replace(whole, close=whole.close + 5, high=whole.high + 5)
    seen.add(s, changed.take(slice(0, 11)))
    got = seen.raw(s)
    np.testing.assert_array_equal(got.close[:7], whole.close[:7])
    np.testing.assert_array_equal(got.close[7:], changed.close[7:10])
    seen.save()
    again = Seen(tmp_path, DAY, market.symbols)
    np.testing.assert_array_equal(again.raw(s).close, got.close)
    assert again.complete()[0] == 2


def test_bars_of_the_day_itself_in_the_history_change_nothing(market: Tables, world: World):
    """Somebody downloaded prices at noon, so the price files hold half of today."""
    first, minutes = DAY - timedelta(days=200), {s: minutes_of(market, s, len(market.days) - 1) for s in market.symbols}
    today = [day_tables(world, {s: as_raw(market, s).between(first, last) for s in market.symbols}, minutes, first, DAY)
             for last in (DAY - timedelta(days=1), DAY)]  # fmt: skip
    for k in ("open", "high", "low", "close", "volume"):
        np.testing.assert_array_equal(getattr(today[0], k), getattr(today[1], k))


def test_a_price_from_the_future_is_not_believed(market: Tables, tmp_path: Path):
    s = market.symbols[0]
    whole = minutes_of(market, s, len(market.days) - 1)
    seen = Seen(tmp_path, DAY, market.symbols)
    seen.add(s, whole.take(np.r_[0:8, 365]), running=8)
    assert seen.complete()[0] == 1
    seen.add(s, whole.take(slice(0, 21)), running=20)
    assert seen.complete()[0] == 4
    np.testing.assert_array_equal(seen.raw(s).close, whole.close[:20])


def test_a_clock_that_is_set_anew_is_measured_again(monkeypatch: pytest.MonkeyPatch):
    """The PC is five minutes fast until Windows corrects it, and later it sleeps for an hour."""
    true, wrong, passed = 1_800_000_000.0, 300.0, 50.0
    fake = SimpleNamespace(time=lambda: true + wrong, monotonic=lambda: passed)
    monkeypatch.setattr(runner_module, "time", fake)
    asked: list[float] = []

    def offset() -> float:
        asked.append(-wrong)
        return -wrong

    c = Clock(offset)
    begin = c.now()
    true, passed = true + 60, passed + 60
    assert c.now() - begin == timedelta(seconds=60) and len(asked) == 1
    wrong = 0.0
    assert c.now() - begin == timedelta(seconds=60) and len(asked) == 2
    true += 3600
    assert c.now() - begin == timedelta(seconds=3660) and len(asked) == 3


def test_without_an_answer_the_clock_follows_the_jump(monkeypatch: pytest.MonkeyPatch):
    """The PC is five minutes fast. Windows corrects it while there is no network, and later the service answers again."""
    true, wrong, passed, answers = 1_800_000_000.0, 300.0, 50.0, True
    monkeypatch.setattr(runner_module, "time", SimpleNamespace(time=lambda: true + wrong, monotonic=lambda: passed))
    asked: list[bool] = []

    def offset() -> float | None:
        asked.append(answers)
        return -wrong if answers else None

    c = Clock(offset)
    begin = c.now()
    answers, wrong = False, 0.0
    assert c.now() == begin and c.offset == 0 and asked == [True, False]
    true, passed = true + 30, passed + 30
    assert c.now() - begin == timedelta(seconds=30) and len(asked) == 2
    true, passed, answers = true + 40, passed + 40, True
    assert c.now() - begin == timedelta(seconds=70) and asked == [True, False, True]


def test_rates_changed_during_the_day_are_noted(market: Tables, world: World, tmp_path: Path):
    r, _, clock = runner(market, world, tmp_path, MORNING)
    r.software = {**r.software, "tables": "morning"}
    clock.at.append((at(11, 2), r.stop.set))
    r.run_day(DAY)
    r.days.chain.close()
    r2, _, _ = runner(market, world, tmp_path, at(11, 3))
    r2.software = {**r2.software, "tables": "noon"}
    assert r2.run_day(DAY) == "closed for today"
    closed = r2.days.closed(DAY)
    assert closed is not None and closed.body["note"] == "rates or tables were changed after the morning"


def test_minutes_add_up_to_the_bars(market: Tables):
    for s in market.symbols[:3]:
        i, d = market.stock(s), len(market.days) - 1
        five, late = five_from_one(minutes_of(market, s, d))
        for k in ("open", "high", "low", "close", "volume"):
            np.testing.assert_allclose(five.column(k), getattr(market, k)[i, d], err_msg=k)
        assert market.late is not None
        np.testing.assert_allclose(late["open"], market.late.open[i, d])
