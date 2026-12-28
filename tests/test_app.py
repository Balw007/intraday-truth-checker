"""The program around the calculations: folders, jobs, pages and the server that hands them out."""

from __future__ import annotations

import http.client
import json
import re
import shutil
import threading
import time
import zipfile
from collections.abc import Iterator
from dataclasses import replace
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from truthchecker.app import pc, work
from truthchecker.app.follow import Follower, candles, last_real_day, practice, replay
from truthchecker.app.jobs import Jobs
from truthchecker.app.place import Choices, Place, load_choices, save_choices
from truthchecker.app.plain import to_json
from truthchecker.app.report import report
from truthchecker.app.server import Pages, Server
from truthchecker.app.views import NotThere, Views, check_text
from truthchecker.app.workspace import SEEN, Workspace
from truthchecker.core.errors import ConfigError, DataError, HoldoutLocked, RegistryBroken, RuleError, TruthError
from truthchecker.core.sessions import Calendar
from truthchecker.data.history import Pieces
from truthchecker.data.markets import Planted, as_raw, invent, minutes_of
from truthchecker.data.raw import Raw, empty, joined
from truthchecker.data.tables import Tables
from truthchecker.live import forward
from truthchecker.live.forward import NotNow
from truthchecker.live.practice import PracticeClock, practice_market
from truthchecker.live.runner import Board
from truthchecker.records.chain import Chain, Row
from truthchecker.records.files import WriterLock
from truthchecker.research.registry import Registry

STOCKS = ("ASIANPAINT", "AXISBANK", "BHARTIARTL", "ICICIBANK", "INFY", "LT", "MARUTI", "SBIN")  # without splits since 2022
HOSTILE = "<img src=x onerror=alert(1)></script><script>alert(2)</script>"


class Shop:
    """A price service with invented prices under real names."""

    name = "invented"

    def __init__(self, t: Tables):
        self.t = replace(t, symbols=STOCKS)

    def history(self, symbol: str, first: date, last: date, minutes: int) -> tuple[Raw, Pieces]:
        if symbol == "TCS":
            raise DataError("no answer")
        if symbol not in STOCKS:
            return empty(symbol, minutes), Pieces(1, 1)
        return as_raw(self.t, symbol).between(first, last), Pieces(1, 0)


def quiet(part: float, text: str) -> None: ...


@pytest.fixture(scope="module")
def ws(calendar: Calendar, config: Path, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Workspace]:
    """A folder of the program after its first download and two tests."""
    root = tmp_path_factory.mktemp("place")
    with pytest.MonkeyPatch.context() as m:
        m.setenv("TRUTHCHECKER_COPIES", str(root / "copies"))
        shutil.copytree(config, root / "config")
        text = (root / "config" / "verdict.yaml").read_text(encoding="utf-8")
        text = text.replace("draws: 9999", "draws: 999 ").replace("paths: 5000", "paths: 300")
        (root / "config" / "verdict.yaml").write_text(text, encoding="utf-8")
        w = Workspace(Place(root))
        t = invent(
            tuple(calendar.full_days(date(2022, 1, 3), date(2026, 12, 24))),
            len(STOCKS),
            seed=8,
            planted=Planted(35),
            minute_history=False,
        )
        told: list[str] = []
        done = work.prices(w, lambda part, text: told.append(text), source=Shop(t))
        assert set(done["shares"]) == set(STOCKS) and "TCS" in done["problems"] and any("AXISBANK" in x for x in told)
        for name in ("opening_breakout", "afternoon_trend"):
            work.test(w, quiet, name, note=HOSTILE)
        yield w


@pytest.fixture(scope="module")
def views(ws: Workspace) -> Views:
    return Views(ws)


@pytest.fixture(scope="module")
def ids(views: Views) -> dict[str, str]:
    return {e["strategy"]: e["id"] for e in views.experiments()}


# --- the folder ------------------------------------------------------------------------------------------------------


def test_choices_are_read_strictly_and_written_whole(tmp_path: Path):
    assert load_choices(tmp_path) == Choices()
    c = Choices("zerodha", ("ema_trend", "opening_breakout"), 9000)
    save_choices(tmp_path, c)
    assert load_choices(tmp_path) == c and "# broker" in (tmp_path / "my_settings.yaml").read_text(encoding="utf-8")
    for wrong in ({"port": 80}, {"follow": ("a", "a")}, {"follow": tuple(map(str, range(13)))}):
        with pytest.raises(ConfigError):
            Choices(**wrong)  # type: ignore[arg-type]
    (tmp_path / "my_settings.yaml").write_text("broker: zerodha\nsecret: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="secret"):
        load_choices(tmp_path)


def test_practice_never_touches_the_real_records(tmp_path: Path):
    real, play = Place(tmp_path), Place(tmp_path, practice=True)
    for k in ("records", "results", "prices", "datasets"):
        assert getattr(real, k) != getattr(play, k)
    assert play.records.is_relative_to(tmp_path / "practice")


def test_another_folder_is_no_fresh_start(config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The locked year and the forward test of a year are used up for every folder of the program on this PC, and tries add up."""
    monkeypatch.setenv("TRUTHCHECKER_COPIES", str(tmp_path / "copies"))
    folders = [tmp_path / k for k in ("first", "second", "practice")]
    for f in folders:
        shutil.copytree(config, f / "config")
    first, second = (Workspace(Place(f)) for f in folders[:2])
    r = first.registry()
    r.same_periods(first.plan)
    r.plan("Ea", {"variants": [{"id": f"v{k}", "values": {"k": k}} for k in range(7)]})
    mine = r.number_of_tries()
    assert mine == 8 and r.tries_elsewhere() == 0 and not r.others()

    s = second.registry()
    s.same_periods(second.plan)
    assert s.tries_elsewhere() == mine and s.tried("any", second.thresholds).by_number == mine + 1  # and the one before the lock
    assert Views(second).overview()["tried"] == mine + 1 and Views(second).overview()["tried_elsewhere"] == mine
    assert s.opened_elsewhere() is None and s.planned_elsewhere(2026) is None
    s.chain.close()

    r.chain.append("forward planned", {"planned_on": "2026-12-28", "rules": {}})
    r.open_holdout({"experiments": ["Ea"], "dataset": "D1", "finals": {}, "opened_on": "2026-12-28"})
    s = second.registry()
    assert s.opened_elsewhere() == str(folders[0] / "records" / "experiments.db") == s.planned_elsewhere(2026)
    assert s.planned_elsewhere(2027) is None
    with pytest.raises(HoldoutLocked, match="by the program in"):
        s.open_holdout({"experiments": ["Eb"], "dataset": "D1", "finals": {}})
    with pytest.raises(NotNow, match="was used by the program in"):
        forward.begin(second.now(s), ["Eb"], second.calendar, second.own_world().terms())
    assert len(s.chain.rows("tried elsewhere")) == 1  # said once, until it changes
    pages = second.read_registry()
    assert pages is not None and pages.opened_elsewhere() == s.opened_elsewhere() != None  # noqa: E711
    # A folder that locks other days could test the locked year as if it were ordinary.
    other = replace(second.plan, holdout=(date(2026, 6, 1), second.plan.holdout[1]))
    third = Registry(tmp_path / "third.db", tmp_path / "copies" / "TruthChecker" / "experiments_third.json")
    with pytest.raises(HoldoutLocked, match="has locked other days"):
        third.same_periods(other)
    # A second copy that cannot be read may hide an opening, and one that cannot be written would.
    damaged = tmp_path / "more" / "experiments_x.json"
    damaged.parent.mkdir()
    damaged.write_text("{")
    lone = Registry(tmp_path / "lone.db", tmp_path / "more" / "experiments_lone.json")
    lone.same_periods(second.plan)
    assert lone.opened_elsewhere() == "a folder whose second copy is damaged" == lone.planned_elsewhere(2030)
    damaged.unlink()
    with monkeypatch.context() as m:
        m.setattr(Chain, "renew_copy", lambda self: "the disk is full")
        for use in (lone.open_holdout, lone.plan_ahead):
            with pytest.raises(HoldoutLocked, match="nothing was used up"):
                use({"experiments": ["Ea"], "dataset": "D1"})
    assert lone.opening() is None
    # Losing the record is no fresh start either.
    r.chain.close()
    path = folders[0] / "records" / "experiments.db"
    path.unlink()
    with pytest.raises(RegistryBroken, match="is gone"):
        first.registry()
    path.with_suffix(".go_on").touch()
    new = first.registry()
    assert new.tries_elsewhere() >= mine and new.opening() is None and new.opened_elsewhere() == "a lost record"
    new.chain.close()

    play = Workspace(Place(folders[2], practice=True))
    book = play.registry()
    assert book.others() == [] and len(list((tmp_path / "copies" / "TruthChecker").glob("*.json"))) == 4
    book.chain.close()
    shutil.rmtree(play.place.records)
    play.registry().chain.close()  # practice can be thrown away at any time


def test_a_new_record_knows_what_was_seen_before(ws: Workspace):
    r = ws.read_registry()
    assert r is not None and r.seen() == set(SEEN) and len(r.chain.rows("seen on holdout")) == 1 == len(r.chain.rows("periods"))


def test_a_dataset_divided_differently_is_refused(ws: Workspace):
    """Somebody moves the locked year in research.yaml and makes a new dataset. Its days cannot be tested."""
    b = ws.bench()
    moved = replace(
        b.plan, development=(b.plan.development[0], date(2026, 6, 30)), holdout=(date(2026, 7, 1), date(2026, 12, 24))
    )
    with pytest.raises(HoldoutLocked, match="divided differently"):
        ws.registry().same_periods(moved)
    ws.registry().same_periods(b.plan)


def test_own_strategies(ws: Workspace):
    own = ws.place.own
    own.mkdir(exist_ok=True)
    text = (Path(__file__).parents[1] / "src/truthchecker/rules/shipped/ema_trend.yaml").read_text(encoding="utf-8")
    try:
        (own / "good.yaml").write_text(text.replace("id: ema_trend", "id: my_trend"), encoding="utf-8")
        (own / "taken.yaml").write_text(text, encoding="utf-8")
        (own / "broken.yaml").write_text("id: [", encoding="utf-8")
        shelf = ws.shelf()
        assert "my_trend" in shelf.own and set(shelf.broken) == {"taken.yaml", "broken.yaml"}
        assert "belongs to another" in shelf.broken["taken.yaml"]
        assert Views(ws).strategies()["broken"] == shelf.broken
    finally:
        shutil.rmtree(own)
    with pytest.raises(RuleError, match="belongs to a strategy of the program"):
        check_text(text)


# --- the work --------------------------------------------------------------------------------------------------------


def test_a_second_download_changes_nothing(ws: Workspace, calendar: Calendar):
    before = ws.newest_dataset()
    raws = {s: ws.history.have(s, 5) for s in STOCKS}

    class Same:
        name = "invented"

        def history(self, symbol: str, first: date, last: date, minutes: int) -> tuple[Raw, Pieces]:
            raw = raws.get(symbol)
            return (raw.between(first, last) if raw is not None else empty(symbol, minutes)), Pieces(1, 0)

    assert work.prices(ws, quiet, source=Same())["dataset"] == before


def test_one_minute_prices_replace_the_estimated_delay(
    calendar: Calendar, config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("TRUTHCHECKER_COPIES", str(tmp_path / "copies"))
    shutil.copytree(config, tmp_path / "config")
    t = invent(tuple(calendar.full_days(date(2022, 1, 3), date(2026, 12, 24))), 2, seed=9)

    class Minutes(Shop):
        def history(self, symbol: str, first: date, last: date, minutes: int) -> tuple[Raw, Pieces]:
            if symbol not in self.t.symbols:
                return empty(symbol, minutes), Pieces(1, 1)
            whole = [minutes_of(self.t, symbol, d) for d, day in enumerate(self.t.days) if first <= day <= last]
            cols = {
                k: np.concatenate([getattr(r, k) for r in whole]) for k in ("start", "open", "high", "low", "close", "volume")
            }
            return Raw(symbol, 1, **cols), Pieces(1, 0)

    shop = Minutes(invent(t.days[:1], len(STOCKS), seed=1))
    shop.t = replace(t, symbols=STOCKS[:2])
    w = Workspace(Place(tmp_path))
    done = work.prices(w, quiet, "minutes", source=shop)
    b = w.bench()
    assert done["dataset"] == b.data.id and b.data.manifest["late_prices"] and b.costs().measured_delay and b.t.late is not None
    assert t.late is not None
    np.testing.assert_allclose(b.t.late.open[0, 100], t.late.open[0, 100], atol=1e-9)
    np.testing.assert_allclose(b.t.close[0, 100], t.close[0, 100], atol=1e-9)
    with pytest.raises(TruthError):
        work.prices(w, quiet, "hourly", source=shop)


def test_looking_and_putting_together_count_as_tries(ws: Workspace, views: Views, ids: dict[str, str]):
    r = ws.read_registry()
    assert r is not None
    calendar = r.result_of(ids["opening_breakout"]).body["calendar"]  # type: ignore[union-attr]
    n = r.tried(calendar, ws.thresholds).count
    work.look(ws, quiet, ids["opening_breakout"])
    kinds = views.experiment(ids["opening_breakout"])["kinds"]
    assert len(kinds) == 17 and r.tried(calendar, ws.thresholds).count == n + 17
    work.joint(ws, quiet, *ids.values())
    assert r.tried(calendar, ws.thresholds).count == n + 18
    c = views.compare(list(ids.values()))
    assert c["together"]["rules"] == sorted(ids.values()) and c["same_days"] and c["correlation"][0][0] == pytest.approx(1)
    for bad in ([], [ids["opening_breakout"]], ["E0000000000", ids["opening_breakout"]]):
        with pytest.raises(NotThere):
            views.compare(bad)


def test_work_on_what_has_changed_is_refused(ws: Workspace, ids: dict[str, str]):
    save_choices(ws.place.config, Choices("zerodha"))  # another broker, another experiment
    try:
        with pytest.raises(TruthError, match="have changed"):
            work.look(ws, quiet, ids["afternoon_trend"])
    finally:
        save_choices(ws.place.config, Choices())
    with pytest.raises(TruthError, match="no experiment"):
        work.look(ws, quiet, "E0000000000")


def test_everything_is_checked_and_a_changed_file_is_found(ws: Workspace, views: Views, ids: dict[str, str]):
    done = work.verify(ws, quiet)
    assert not done["problems"] and done["datasets"] == 1 and done["files"] == 4 and done["rows"] > 8
    path = ws.place.results / ids["opening_breakout"] / "trades_walk_forward.csv"
    whole = path.read_bytes()
    try:
        path.write_bytes(whole.replace(b"buy", b"BUY", 1))
        assert len(work.verify(ws, quiet)["problems"]) == 1
        with pytest.raises(DataError, match="was changed"):
            views.trades(ids["opening_breakout"], "walk")
        path.unlink()
        with pytest.raises(NotThere, match="was deleted"):
            views.trades(ids["opening_breakout"], "walk")
    finally:
        path.write_bytes(whole)


def test_a_piece_of_work_tells_how_far_it_is(ws: Workspace, capsys: pytest.CaptureFixture[str]):
    assert work.main(ws.place.root, "verify", [], ws) == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert "part" in lines[0] and lines[-1]["done"]["problems"] == []
    assert work.main(ws.place.root, "look", ["E0000000000"], ws) == 1
    assert "no experiment" in json.loads(capsys.readouterr().out.splitlines()[-1])["error"]


def wait(jobs: Jobs, seconds: float = 60) -> dict[str, Any]:
    end = time.time() + seconds
    while jobs.now()["state"] in ("running", "cancelling") and time.time() < end:
        time.sleep(0.05)
    return jobs.now()


def test_jobs_run_in_their_own_process(ws: Workspace):
    jobs = Jobs(ws.place.root)
    assert jobs.now() == {"state": "idle"}
    jobs.start("look", "E0000000000")
    with pytest.raises(TruthError, match="running already"):
        jobs.start("verify")
    s = wait(jobs)
    assert (s["state"], s["n"]) == ("failed", 1) and "no experiment" in s["error"]
    jobs.start("test", "afternoon_trend", "", "again")
    time.sleep(0.5)
    jobs.cancel()
    assert wait(jobs)["state"] == "cancelled"
    with pytest.raises(TruthError):
        jobs.start("rm")


# --- what the pages show ---------------------------------------------------------------------------------------------


def test_numbers_on_the_pages_are_those_on_record(ws: Workspace, views: Views, ids: dict[str, str]):
    r = ws.read_registry()
    assert r is not None
    body = r.result_of(ids["opening_breakout"]).body  # type: ignore[union-attr]
    row = next(x for x in views.overview()["strategies"] if x["id"] == "opening_breakout")["test"]
    best = body["in_hindsight"]["trades"]
    assert (row["before_bps"], row["after_bps"], row["trades"]) == (
        best["before_costs_bps"],
        best["expectancy_bps"],
        best["trades"],
    )
    d = views.experiment(ids["opening_breakout"])
    assert d["final_series"] == body["series"][body["final"]["id"]] and len(d["days"]) == len(d["final_series"]) == 966
    assert d["result"]["hash"] == r.result_of(ids["opening_breakout"]).hash  # type: ignore[union-attr]
    t = views.trades(ids["opening_breakout"], "walk")
    at = {day: k for k, day in enumerate(d["days"])}
    first = len(d["days"]) - len(body["walk_series"])
    if body["measures"]["orders_of_service"] == 1:
        for day, (_, net) in t["by_day"].items():
            assert body["walk_series"][at[day] - first] * 1e-7 * 500_000 == pytest.approx(net, abs=0.4)
    assert len(t["rows"]) == body["measures"]["trades"]["trades"] or body["measures"]["orders_of_service"] > 1


def test_an_old_confirmation_does_not_cover_new_numbers(ws: Workspace, ids: dict[str, str], monkeypatch: pytest.MonkeyPatch):
    """Confirmed on unseen days, then the program was corrected and the test brings other numbers."""
    r = ws.read_registry()
    assert r is not None
    e = ids["opening_breakout"]
    [first] = [q for q in r.chain.rows("result") if q.body["experiment"] == e]
    told = {"verdict": "WORTH PAPER TRADING", "stage": "confirmed", "summary": "", "checks": [], "open_points": [], "next": []}
    plan, answer = first.n + 1, {"plan": first.n + 1, "sessions": [], "rules": {e: {"judgement": told}}}
    changed = {**first.body, "series": {k: [v + 1 for v in x] for k, x in first.body["series"].items()}}
    real = Chain.rows

    def shown(*extra: Row) -> Any:
        r = ws.read_registry()
        assert r is not None
        monkeypatch.setattr(
            Chain,
            "rows",
            lambda self, *kinds, since=0: [*real(self, *kinds, since=since), *(x for x in extra if x.kind in kinds)],
        )
        found = Views(ws)._unseen(ws.now(r), e)
        monkeypatch.setattr(Chain, "rows", real)
        return found

    good = Row(plan + 1, first.at, "forward result", answer, "")
    again = Row(plan + 2, first.at, "result", changed, "")
    assert shown(good) is not None and shown(good, Row(plan + 2, first.at, "result", first.body, "")) is not None
    assert shown(good, again) is None
    bad = {**answer, "rules": {e: {"judgement": {**told, "verdict": "REJECTED"}}}}
    assert shown(Row(plan + 1, first.at, "forward result", bad, ""), again) is not None  # a rejection stays


def test_results_about_older_prices_or_other_charges_say_so(ws: Workspace, ids: dict[str, str], monkeypatch: pytest.MonkeyPatch):
    def flags() -> tuple[bool, bool, bool]:
        t = next(x for x in Views(ws).overview()["strategies"] if x["id"] == "opening_breakout")["test"]
        return t["other_prices"], t["other_charges"], t["again"]

    assert flags() == (False, False, False)
    save_choices(ws.place.config, Choices("zerodha"))
    try:
        assert flags() == (False, True, False)
    finally:
        save_choices(ws.place.config, Choices())
    monkeypatch.setattr(ws, "newest_dataset", lambda: "Dnew")
    assert flags() == (True, False, False)


def test_what_a_trade_costs(server: Server, views: Views):
    code, _, body = ask(server, "GET", "/api/costs?price=1000&shares=50&side=buy&broker=zerodha")
    x = json.loads(body)
    assert code == 200 and x["value"] == 50_000 and x["charges"]["brokerage"] == 30.0 and x["charges"]["stt"] == 12.5
    assert sum(x["charges"].values()) / 50 <= x["move"] <= sum(x["charges"].values()) / 50 + 0.03
    assert x["slippage"]["by_time"]["10:15 to 15:00"]["enter"] > 0 and all(r["source"].startswith("https://") for r in x["rates"])
    for wrong in ("price=-1", "price=1e9", "price=abc", "shares=0.5", "broker=../x", "shares=0", "side=both", "broker=nobody"):
        assert ask(server, "GET", f"/api/costs?{wrong}")[0] in (403, 404, 409), wrong


def test_the_other_pages(ws: Workspace, views: Views):
    d = views.data()
    assert len(d["files"]) == 60 and sum(bool(f["bars"]) for f in d["files"]) == 8 and d["datasets"][0]["coverage"]["share"] < 0.2
    text = json.dumps(d["datasets"][0]["problems"])
    assert "2026-" not in text  # findings on the locked days stay locked
    r = views.records()
    assert [b["title"] for b in r["books"]] == ["Tests", "Days with pretend money"] and r["books"][0]["lines"][0]["n"] == r[
        "books"
    ][0]["rows"]
    assert all(x["text"] for x in r["books"][0]["lines"]) and "verdict.yaml" in r["settings"]
    assert views.journal()["days"] == [] and {b["id"] for b in views.settings()["brokers"]} >= {"zerodha", "groww"}
    s = views.strategies()
    assert (len(s["strategies"]) == 9 and s["functions"]["ema"]["takes"] == ["number", "count"]) or s["functions"]["ema"]["about"]
    for bad in ("2026-13-01", "2026-12-28"):
        with pytest.raises(NotThere):
            views.day(bad)


def test_answers_are_json_that_browsers_read():
    assert json.loads(to_json({"a": float("nan"), "b": [1.5, float("inf")], "c": date(2026, 1, 2)})) == {
        "a": None,
        "b": [1.5, None],
        "c": "2026-01-02",
    }


def test_the_report_is_one_file_and_harmless(views: Views, ids: dict[str, str]):
    """It holds everything, needs nothing from outside, and texts from the owner cannot turn into code."""
    page = report(views, ids["opening_breakout"]).decode()
    assert not re.findall(r"(?:src|href)=[\"']?https?://", page) and "{{" not in page.split("<script")[0]
    head, data = page.split('<script type="application/json" id="data">')
    data = data.split("</script>")[0]
    assert "<" not in data and json.loads(data)["plan"]["note"] == HOSTILE and "default-src 'none'" in head
    with pytest.raises(NotThere):
        report(views, "E0000000000")


# --- the server ------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def server(ws: Workspace) -> Iterator[Server]:
    s = Server(0, Pages(ws, Jobs(ws.place.root), Board()))
    threading.Thread(target=s.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
    yield s
    s.shutdown()
    s.server_close()


def ask(s: Server, method: str, path: str, body: Any = None, **headers: str) -> tuple[int, dict[str, str], bytes]:
    c = http.client.HTTPConnection("127.0.0.1", s.server_port, timeout=20)
    given = {"Host": f"127.0.0.1:{s.server_port}", **{k.replace("_", "-"): v for k, v in headers.items()}}
    raw = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
    c.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
    if raw is not None and "Content-Length" not in given:
        given["Content-Length"] = str(len(raw))
    for k, v in given.items():
        c.putheader(k, v)
    c.endheaders(raw)
    r = c.getresponse()
    out = r.status, {k.lower(): v for k, v in r.getheaders()}, r.read()
    c.close()
    return out


def post(s: Server, path: str, body: Any, **headers: str) -> tuple[int, Any]:
    more = {"Origin": f"http://127.0.0.1:{s.server_port}", "Content_Type": "application/json", **headers}
    code, _, raw = ask(s, "POST", path, body, **{k: v for k, v in more.items() if v})
    return code, json.loads(raw)


def test_pages_are_served_with_strict_headers(server: Server, ids: dict[str, str]):
    for path in ("/", "/app.css", "/app.js", "/charts.js", "/tests.js", "/icon.svg", "/anek.woff2", "/api/state", "/api/overview", "/api/experiments",
                 "/api/strategies", "/api/data", "/api/records", "/api/journal", "/api/settings", "/api/job", f"/api/experiment/{ids['opening_breakout']}",
                 f"/api/trades/{ids['opening_breakout']}/best", f"/report/{ids['opening_breakout']}.html", f"/files/{ids['opening_breakout']}/trades_walk_forward.csv"):  # fmt: skip
        code, h, body = ask(server, "GET", path)
        assert (
            code == 200
            and body
            and "default-src 'none'" in h["content-security-policy"]
            and h["x-content-type-options"] == "nosniff"
        ), path
        if path.startswith("/api/"):
            json.loads(body)
        code, h2, body = ask(server, "HEAD", path)
        assert code == 200 and not body and h2["content-length"] == h["content-length"]


@pytest.mark.parametrize("path", [
    "/../config/verdict.yaml", "/%2e%2e/config/verdict.yaml", "/files/E0123456789/../../config/verdict.yaml", "/files/../../../etc/passwd", "/api/", "/api/state/..",
    "/api/experiment/E0123456789", "/api/trades/x/walk", "/report/..%2f.html", "/web/app.js", "/app.js.map", "/report.html", "/api/day/2026-12-28",
])  # fmt: skip
def test_nothing_else_is_handed_out(server: Server, path: str):
    code, _, body = ask(server, "GET", path)
    assert code == 404 and "error" in json.loads(body)


def test_only_these_pages_may_talk_to_the_program(server: Server):
    port = server.server_port
    assert ask(server, "GET", "/api/state", Host="evil.example")[0] == 403  # a name on the internet that points to this PC
    assert ask(server, "GET", "/api/state", Host=f"127.0.0.1:{port + 1}")[0] == 403
    assert ask(server, "GET", "/api/state", Host=f"localhost:{port}")[0] == 200
    for site, code in (("cross-site", 403), ("same-site", 403), ("same-origin", 200), ("none", 200)):
        assert ask(server, "GET", "/api/state", Sec_Fetch_Site=site)[0] == code
    assert ask(server, "GET", "/", Sec_Fetch_Site="cross-site")[0] == 200  # a link to the first page may be anywhere
    ok = {"text": "x"}
    assert post(server, "/do/check", ok)[0] == 409  # let in, and the text is not a strategy
    for wrong in ({"Origin": ""}, {"Origin": "http://evil.example"}, {"Origin": "null"}, {"Origin": f"http://127.0.0.1:{port + 1}"},
                  {"Content_Type": "text/plain"}, {"Content_Type": ""}, {"Host": "evil.example"}):  # fmt: skip
        assert post(server, "/do/check", ok, **wrong)[0] == 403, wrong
    assert post(server, "/do/check", b"{")[0] == 403 and post(server, "/do/check", b"[1]")[0] == 404
    assert post(server, "/api/state", {})[0] == 404 and post(server, "/do/format_disk", {})[0] == 404
    assert ask(server, "PUT", "/do/check", b"{}")[0] == 501


def test_a_huge_or_endless_request_is_refused(server: Server):
    assert post(server, "/do/check", b"{}", Content_Length="1000000000")[0] == 403
    assert post(server, "/do/check", b"{}", Content_Length="\u00b2")[0] == 403
    assert post(server, "/do/check", b"{}", Content_Length="-1")[0] == 403


def test_what_cannot_be_done_twice_has_to_be_confirmed(server: Server, ids: dict[str, str]):
    e = {"experiments": [ids["opening_breakout"]]}
    for path in ("/do/holdout", "/do/plan_ahead"):
        code, x = post(server, path, e)
        assert code == 403 and "confirmed" in x["error"]
    assert (
        post(server, "/do/joint", {"experiments": []})[0] == 403
        and post(server, "/do/joint", {"experiments": ["a", "b"]})[0] == 403
    )
    assert post(server, "/do/test", {"strategy": "../x"})[0] == 403 and post(server, "/do/test", {"strategy": 5})[0] == 403


def test_settings_from_the_page(server: Server, ws: Workspace):
    try:
        code, x = post(server, "/do/settings", {"broker": "zerodha", "follow": ["ema_trend"]})
        assert code == 200 and x["broker"] == "zerodha" and ws.choices == Choices("zerodha", ("ema_trend",))
        assert (
            post(server, "/do/settings", {"broker": "nobody"})[0] == 409
            and post(server, "/do/settings", {"follow": ["nothing"]})[0] == 403
        )
        assert ws.choices.broker == "zerodha"
        assert [a.id for a in ws.accounts()] == ["ema_trend"]
    finally:
        save_choices(ws.place.config, Choices())


def test_a_strategy_from_the_page(server: Server, ws: Workspace):
    script = (Path(__file__).parents[1] / "src/truthchecker/app/web/app.js").read_text(encoding="utf-8")
    template = script.split("const TEMPLATE = `")[1].split("`;")[0]
    code, x = post(server, "/do/check", {"text": template})
    assert code == 200 and x["settings"] == 2 and any("Buy when" in w for w in x["words"])
    assert not ws.place.own.exists()
    assert post(server, "/do/save", {"text": template.replace("id: my_first_idea", "id: nul")})[0] == 403  # a device on Windows
    hostile = template.replace("My first idea", "'" + HOSTILE + "'", 1)
    try:
        code, x = post(server, "/do/save", {"text": hostile})
        assert code == 200 and (ws.place.own / "my_first_idea.yaml").read_text(encoding="utf-8") == hostile
        assert x["title"] == HOSTILE  # kept as a text; the pages show it as one
    finally:
        shutil.rmtree(ws.place.own)
    for wrong in (
        "import os",
        template.replace("close > vwap", "__import__('os').system('x')"),
        template.replace("id: my_first_idea", "id: ../../x"),
    ):
        code, x = post(server, "/do/save", {"text": wrong})
        assert code == 409 and x["error"]
    assert not ws.place.own.exists()


def test_an_unexpected_error_is_not_told_in_detail(server: Server, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(server.pages.views, "overview", lambda: 1 / 0)
    monkeypatch.setattr(server.pages, "read", lambda path, query: 1 / 0)
    code, _, body = ask(server, "GET", "/api/overview")
    assert code == 500 and "division" not in body.decode() and "logs" in body.decode()


# --- the live part and the PC ----------------------------------------------------------------------------------------


def test_a_practice_day_from_start_to_end(config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TRUTHCHECKER_COPIES", str(tmp_path / "copies"))
    shutil.copytree(config, tmp_path / "config")
    save_choices(tmp_path / "config", Choices(follow=("opening_breakout", "ema_trend")))
    w = Workspace(Place(tmp_path, practice=True))
    f = practice(w, stocks=4, speed=float("inf"))
    f.start()
    end = time.time() + 120
    while "practice day is over" not in f.board.read()["status"] and time.time() < end:
        time.sleep(0.2)
    f.close()
    f.join(10)
    assert not f.is_alive() and "over" in f.board.read()["status"]
    j = Views(w).journal()
    assert len(j["days"]) == 1 and j["days"][0]["closed"] and set(j["days"][0]["accounts"]) == {"opening_breakout", "ema_trend"}
    d = Views(w).day(j["days"][0]["day"])
    assert len(d["steps"]) == 75 and d["closed"]["accounts"] and j["quality"]["bars_followed"] == 75
    assert not (tmp_path / "records").exists() and (tmp_path / "practice" / "records" / "days.db").exists()


class Service:
    """Speaks like Upstox did on the evening of 28 December 2026: the past without today, today up to the closing auction."""

    name = "upstox"

    def __init__(self, w: Workspace, day: date):
        self.day = day
        _, self.t = practice_market(w.own_world(), day, 20)
        self.names = sorted(s for s in w.universe.on(day) if w.own_world().actions.known(s))
        self.clock_offset = 0.0

    def _of(self, symbol: str) -> str:
        return self.t.symbols[self.names.index(symbol)]

    def history(self, symbol: str, first: date, last: date, minutes: int) -> tuple[Raw, Pieces]:
        if minutes == 1:
            return empty(symbol, 1), Pieces(1, 1)
        whole = as_raw(self.t, self._of(symbol)).between(first, min(last, self.day - timedelta(days=1)))
        return replace(whole, symbol=symbol), Pieces(1, 0)

    def today(self, symbol: str, minutes: int = 1) -> Raw:
        whole = replace(minutes_of(self.t, self._of(symbol), self.t.days.index(self.day)), symbol=symbol)
        end, price = whole.start[-1] + 1 + np.arange(10), np.full(10, whole.close[-1])
        volume = np.r_[np.zeros(9), 365_338.0]
        return joined(whole, Raw(symbol, 1, end, price, price, price, price, volume))


def test_the_replay_of_a_real_day(config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TRUTHCHECKER_COPIES", str(tmp_path / "copies"))
    shutil.copytree(config, tmp_path / "config")
    save_choices(tmp_path / "config", Choices(follow=("opening_breakout", "ema_trend")))
    w = Workspace(Place(tmp_path, practice=True, replay=True))
    day, evening = date(2026, 12, 28), datetime(2026, 12, 28, 22, 0)
    seen = []
    for _ in range(2):  # it can be seen as often as one likes
        w.start_anew()
        f = replay(w, Service(w, day), float("inf"), evening)
        f.start()
        end = time.time() + 120
        while "replay is over" not in f.board.read()["status"] and time.time() < end:
            time.sleep(0.2)
        f.close()
        f.join(10)
        d = Views(w).day(day.isoformat())
        assert "over" in f.board.read()["status"] and len(d["steps"]) == 75
        assert not any(s["late"] for s in d["steps"])
        seen.append([a["trades"] for a in d["closed"]["accounts"]])
    assert seen[0] == seen[1] and sum(map(len, seen[0])) > 0
    assert not (tmp_path / "records").exists() and not (tmp_path / "copies").exists()
    with pytest.raises(DataError):
        Workspace(Place(tmp_path)).start_anew()


def test_the_chart_of_one_share(config: Path, tmp_path: Path):
    shutil.copytree(config, tmp_path / "config")
    w = Workspace(Place(tmp_path))
    x = Service(w, date(2026, 12, 28))
    f = Follower(w, x, PracticeClock(datetime(2026, 12, 28, 22, 0)))
    assert f.chart("") == {"shares": []}  # nothing is running yet
    asked = []
    whole = x.today("ITC")

    def today(symbol: str, minutes: int = 1) -> Raw:
        asked.append(symbol)
        if len(asked) > 1:
            raise DataError("no answer")
        return whole

    f.runner = SimpleNamespace(symbols=("ITC", "TCS"), source=SimpleNamespace(today=today))  # type: ignore[assignment]
    c = f.chart("ITC")
    assert len(c["bars"]) == 75 and c["until"] == "15:30" and c["day"] == "2026-12-28" and c["problem"] is None
    first = whole.take(slice(0, 5))
    assert c["bars"][0] == [0, first.open[0], first.high.max(), first.low.min(), first.close[-1]]
    assert f.chart("ITC") == c and asked == ["ITC"]  # not asked again within some seconds
    f._charts["ITC"] = (float("-inf"), f._charts["ITC"][1])
    again = f.chart("ITC")
    assert again["bars"] == c["bars"] and again["problem"] == "no answer"
    assert candles(empty("ITC", 1)) == {"bars": []}
    half = candles(whole.take(slice(0, 7)))
    assert len(half["bars"]) == 2 and half["until"] == "09:22"
    with pytest.raises(DataError):
        f.chart("../config")


def test_locked_days_are_not_replayed(config: Path, tmp_path: Path):
    shutil.copytree(config, tmp_path / "config")
    w = Workspace(Place(tmp_path))
    assert last_real_day(w, datetime(2026, 12, 29, 8, 0)) == date(2026, 12, 28)
    assert last_real_day(w, datetime(2026, 12, 29, 15, 44)) == date(2026, 12, 28)
    assert last_real_day(w, datetime(2026, 12, 29, 15, 45)) == date(2026, 12, 29)
    for early in (datetime(2026, 12, 28, 15, 0), datetime(2026, 12, 25, 12, 0)):
        with pytest.raises(DataError, match="locked"):
            last_real_day(w, early)


def test_a_running_forward_test_keeps_its_costs_and_limits(config: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TRUTHCHECKER_COPIES", str(tmp_path / "copies"))
    shutil.copytree(config, tmp_path / "config")
    save_choices(tmp_path / "config", Choices("zerodha"))
    w = Workspace(Place(tmp_path))
    planned = w.world().terms()
    assert w.own_world().under(json.loads(json.dumps(planned))).terms() == planned
    row = w.registry().chain.append("forward planned", {"planned_on": "2026-12-28", "rules": {}, "terms": planned})
    save_choices(tmp_path / "config", Choices("kotakneo"))
    path = tmp_path / "config" / "fills.yaml"
    path.write_text(path.read_text(encoding="utf-8").replace("market_factor: ", "market_factor: 1"), encoding="utf-8")
    w = Workspace(Place(tmp_path))
    assert w.own_world().terms() != planned == w.world().terms() and w.world().charges.plan.title == "Zerodha"
    w.registry().chain.append("forward result", {"plan": row.n, "rules": {}})
    assert w.world().terms() == w.own_world().terms()


def test_without_strategies_the_live_part_waits(ws: Workspace):
    f = Follower(ws, source=Shop(ws.bench().t))  # type: ignore[arg-type]
    f.start()
    end = time.time() + 20
    while "no strategy" not in f.board.read()["status"] and time.time() < end:
        time.sleep(0.05)
    f.close()
    f.join(10)
    assert not f.is_alive() and "no strategy" in f.board.read()["status"]


def test_this_pc(ws: Workspace, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch):
    def no_internet(folder: Path, root: Path) -> str:
        raise TruthError("no answer")

    monkeypatch.setattr(pc, "CHECKS", tuple((t, no_internet if t == "Price service" else f, must) for t, f, must in pc.CHECKS))
    assert pc.check(ws.place.root) == 0
    out = capsys.readouterr().out
    assert "BAD" not in out and "a changed row is noticed" in out and "[ ? ] Price service" in out
    monkeypatch.setattr(pc, "CHECKS", (("Broken", lambda a, b: str(1 / 0), True),))
    assert pc.check(ws.place.root) == 1 and "ZeroDivisionError" in capsys.readouterr().out


def test_the_help_file_holds_no_prices(ws: Workspace):
    with zipfile.ZipFile(pc.pack(ws.place.root)) as z:
        names = z.namelist()
    assert (
        "about.txt" in names and "records/experiments.db" in names and not [n for n in names if n.endswith((".parquet", ".npz"))]
    )


def test_a_second_start_is_noticed(ws: Workspace, capsys: pytest.CaptureFixture[str]):
    from truthchecker.app.cli import main

    with WriterLock(ws.place.records / "running.lock", "The program"):
        assert main(["start", "--folder", str(ws.place.root), "--no-browser"]) == 0
    assert "running already" in capsys.readouterr().out
    assert main(["start", "--folder", str(ws.place.root / "config")]) == 2


def test_invented_numbers_agree(ws: Workspace):
    assert np.isfinite(ws.bench().costs().enter[:, 60:, 10:60]).all()
