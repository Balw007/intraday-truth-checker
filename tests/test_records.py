from __future__ import annotations

import json
import multiprocessing as mp
import os
import shutil
import signal
import sqlite3
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import pytest

from truthchecker.core.errors import RegistryBroken, TruthError
from truthchecker.records.chain import Chain, copy_for, read_copy
from truthchecker.records.files import FileBusy, WriterLock, patiently, read_bytes, write_folder, write_whole


def make(tmp_path: Path, n: int = 5) -> Chain:
    c = Chain(tmp_path / "r.db", "test", tmp_path / "copy" / "r.json")
    for i in range(n):
        c.append("note", {"i": i, "text": "é ₹"})
    return c


def tamper(path: Path, *statements: str) -> None:
    db = sqlite3.connect(path)
    for name in ("rows_no_update", "rows_no_delete", "rows_in_order"):
        db.execute(f"DROP TRIGGER {name}")
    for s in statements:
        db.execute(s)
    db.commit()
    db.close()


def test_rows_come_back_as_they_were(tmp_path: Path):
    make(tmp_path)
    c = Chain(tmp_path / "r.db", "test", tmp_path / "copy" / "r.json")
    assert [r.body["i"] for r in c.rows("note")] == [0, 1, 2, 3, 4] and c.head()[0] == 6
    assert c.rows("note")[0].body["text"] == "é ₹" and c.counts() == {"opened": 1, "note": 5}


@pytest.mark.parametrize("sql", [
    "UPDATE rows SET body='{}' WHERE n=3", "DELETE FROM rows WHERE n=3",
    "INSERT OR REPLACE INTO rows VALUES (3,'a','note','{}','x','y')", "INSERT INTO rows VALUES (9,'a','note','{}','x','y')",
])  # fmt: skip
def test_ordinary_edits_are_refused(tmp_path: Path, sql: str):
    make(tmp_path).close()
    db = sqlite3.connect(tmp_path / "r.db")
    with pytest.raises(sqlite3.IntegrityError):
        db.execute(sql)


@pytest.mark.parametrize("statement", [
    "UPDATE rows SET body='{\"i\":99}' WHERE n=3", "DELETE FROM rows WHERE n=3", "DELETE FROM rows WHERE n>4",
    "UPDATE rows SET at='2020' WHERE n=6", "UPDATE rows SET kind='result' WHERE n=2",
])  # fmt: skip
def test_forced_edits_are_noticed(tmp_path: Path, statement: str):
    make(tmp_path).close()
    tamper(tmp_path / "r.db", statement)
    with pytest.raises(RegistryBroken):
        Chain(tmp_path / "r.db", "test", tmp_path / "copy" / "r.json")


def test_a_lost_or_older_file_is_noticed(tmp_path: Path):
    c = make(tmp_path)
    old = c.back_up(tmp_path / "backups", date(2026, 12, 27))
    c.append("note", {"i": 5})
    c.close()
    (tmp_path / "r.db").unlink()
    with pytest.raises(RegistryBroken, match="knows an earlier one"):
        Chain(tmp_path / "r.db", "test", tmp_path / "copy" / "r.json")
    (tmp_path / "r.db").write_bytes(old.read_bytes())
    with pytest.raises(RegistryBroken, match="older file"):
        Chain(tmp_path / "r.db", "test", tmp_path / "copy" / "r.json")


def test_a_record_cannot_stand_in_for_another(tmp_path: Path):
    make(tmp_path).close()
    with pytest.raises(RegistryBroken, match="not the record"):
        Chain(tmp_path / "r.db", "demo")


def test_all_rows_or_none(tmp_path: Path):
    c = make(tmp_path)
    with pytest.raises(ValueError):
        c.append_all([("a", {"x": 1}), ("b", {"x": float("nan")})])
    assert c.head()[0] == 6
    c.verify()


def test_backups_are_whole_and_only_ten_stay(tmp_path: Path):
    c = make(tmp_path)
    for d in range(1, 14):
        p = c.back_up(tmp_path / "b", date(2026, 12, d))
    assert len(list((tmp_path / "b").glob("*.db"))) == 10
    assert Chain(p, "test").head() == c.head()


def _append_many(folder: str, who: int) -> None:
    c = Chain(Path(folder) / "r.db", "test", Path(folder) / "copy" / f"{who}.json")
    for i in range(60):
        c.append("note", {"who": who, "i": i})


def test_two_programs_do_not_break_the_chain(tmp_path: Path):
    Chain(tmp_path / "r.db", "test").close()
    ps = [mp.get_context("spawn").Process(target=_append_many, args=(str(tmp_path), k)) for k in range(2)]
    for p in ps:
        p.start()
    for p in ps:
        p.join(60)
    assert [p.exitcode for p in ps] == [0, 0]
    assert Chain(tmp_path / "r.db", "test").counts()["note"] == 120


@pytest.mark.skipif(sys.platform == "win32", reason="uses kill -9")
def test_hard_stops_never_raise_a_false_alarm(tmp_path: Path):
    code = ("import sys;from pathlib import Path;from truthchecker.records.chain import Chain\n"
            "c=Chain(Path(sys.argv[1])/'r.db','test',Path(sys.argv[1])/'copy'/'r.json');print('go',flush=True)\n"
            "while True: c.append('note',{'x':1})")  # fmt: skip
    n = 0
    for k in range(12):
        p = subprocess.Popen([sys.executable, "-c", code, str(tmp_path)], stdout=subprocess.PIPE)
        assert p.stdout is not None
        p.stdout.readline()
        time.sleep(0.03 + 0.011 * k)
        os.kill(p.pid, signal.SIGKILL)
        p.wait()
        now = Chain(tmp_path / "r.db", "test", tmp_path / "copy" / "r.json").head()[0]
        assert now >= n
        n = now
    assert n > 12


# --- files -----------------------------------------------------------------------------------------------------------


def test_the_old_file_survives_a_failed_write(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    p = tmp_path / "a.txt"
    write_whole(p, b"old")

    def broken(*_: object) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(os, "replace", broken)
    with pytest.raises(OSError):
        write_whole(p, b"new")
    assert p.read_bytes() == b"old" and [x.name for x in tmp_path.iterdir()] == ["a.txt"]


def test_waits_for_a_file_another_program_holds():
    tries, naps = [0], []

    def action() -> str:
        tries[0] += 1
        if tries[0] < 4:
            raise PermissionError(13, "in use")
        return "ok"

    assert patiently(action, "f", sleep=naps.append) == "ok" and len(naps) == 3

    def never() -> None:
        raise PermissionError(13, "in use")

    with pytest.raises(FileBusy, match="in use by another program"):
        patiently(never, "prices.parquet", patience=1, sleep=lambda s: None)


def test_a_folder_appears_whole_and_is_never_overwritten(tmp_path: Path):
    def fill(p: Path) -> None:
        (p / "a").write_text("1")

    def fails(p: Path) -> None:
        (p / "a").write_text("1")
        raise RuntimeError("stopped")

    with pytest.raises(RuntimeError):
        write_folder(tmp_path / "x", fails)
    assert list(tmp_path.iterdir()) == []
    write_folder(tmp_path / "x", fill)
    with pytest.raises(TruthError, match="never overwritten"):
        write_folder(tmp_path / "x", fill)


def test_only_one_writer(tmp_path: Path):
    with WriterLock(tmp_path / "l", "The bot"), pytest.raises(FileBusy, match="already running"):
        WriterLock(tmp_path / "l", "The bot").acquire()
    WriterLock(tmp_path / "l", "The bot").acquire()


def test_copy_holds_the_counts(tmp_path: Path):
    make(tmp_path)
    assert json.loads((tmp_path / "copy" / "r.json").read_text())["counts"] == {"opened": 1, "note": 5}


def test_a_missing_second_copy_goes_on_record(tmp_path: Path):
    """Rows cut off together with the copy cannot be proven, but that the copy was gone can be seen for ever."""
    make(tmp_path).close()
    copy = next(tmp_path.rglob("*.json"))
    path = next(tmp_path.rglob("*.db"))
    copy.unlink()
    tamper(path, "DELETE FROM rows WHERE n > 3")
    c = Chain(path, "test", copy)
    assert c.counts()["second copy started again"] == 1 and c.rows("second copy started again")[0].body == {"rows_before": 3}
    assert copy.exists()
    c.close()
    Chain(path, "test", copy).close()
    assert Chain(path, "test", copy).counts()["second copy started again"] == 1


def test_the_second_copy_belongs_to_the_record_not_to_the_folder(tmp_path: Path):
    """A folder that was moved goes on. If it was copied, only one of the two records can."""
    one, two, copies = tmp_path / "one" / "r.db", tmp_path / "two" / "r.db", tmp_path / "copies"
    copy = copy_for(one, "test", copies)
    c = Chain(one, "test", copy)
    c.append("row", {"i": 1})
    c.close()
    assert copy.exists() and copy.stem.startswith("r_") and copy_for(one, "test", copies) == copy

    two.parent.mkdir()
    one.rename(two)
    c = Chain(two, "test", copy_for(two, "test", copies))
    c.append("row", {"i": 2})
    c.close()

    three = tmp_path / "three" / "r.db"
    three.parent.mkdir()
    shutil.copy(two, three)
    assert copy_for(three, "test", copies) == copy
    c = Chain(three, "test", copy)
    c.append("row", {"i": 3})
    c.close()
    with pytest.raises(RegistryBroken, match=r"It goes on in .*three"):
        Chain(two, "test", copy)
    shutil.copy(three, two)
    assert Chain(two, "test", copy).counts() == {"opened": 1, "row": 3}


def test_a_record_that_vanished_is_not_simply_begun_again(tmp_path: Path):
    path, copies = tmp_path / "r.db", tmp_path / "copies"
    Chain(path, "test", copy_for(path, "test", copies)).close()
    path.unlink()
    with pytest.raises(RegistryBroken, match="is gone, but its second copy"):
        copy_for(path, "test", copies)
    assert not path.exists()
    (tmp_path / "r.go_on.txt").touch()  # on purpose, and Windows likes to add .txt
    new = copy_for(path, "test", copies)
    assert path.exists() and not (tmp_path / "r.go_on.txt").exists() and not new.exists()
    [old] = copies.glob("r_lost*.json")
    assert read_copy(old)["counts"] == {"opened": 1}


def test_an_older_backup_can_be_put_back_on_purpose(tmp_path: Path):
    path, copies = tmp_path / "r.db", tmp_path / "copies"
    copy = copy_for(path, "test", copies)
    c = Chain(path, "test", copy)
    c.append("row", {"i": 1})
    old = c.back_up(tmp_path / "backup", date(2026, 12, 28))
    c.append("row", {"i": 2})
    c.close()
    shutil.copy(old, path)
    with pytest.raises(RegistryBroken, match=r"make an empty file named r.go_on"):
        Chain(path, "test", copy_for(path, "test", copies))
    (tmp_path / "r.go_on").touch()
    c = Chain(path, "test", copy_for(path, "test", copies))
    assert c.counts() == {"opened": 1, "row": 1, "second copy started again": 1}
    [lost] = copies.glob("r_lost*.json")
    assert read_copy(lost)["counts"]["row"] == 2


def test_a_full_disk_is_named_and_adds_nothing(tmp_path: Path):
    c = make(tmp_path)
    n = c.head()[0]
    pages = c._db.execute("PRAGMA page_count").fetchone()[0]
    c._db.execute(f"PRAGMA max_page_count={pages}")
    with pytest.raises(TruthError, match="nothing was added: database or disk is full"):
        c.append("experiment", {"text": "x" * 200_000})
    c._db.execute("PRAGMA max_page_count=1000000")
    c.append("experiment", {"i": 1})
    assert c.head()[0] == n + 1
    c.verify()


def test_a_copy_that_lags_is_told_and_repaired(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    c = make(tmp_path)
    with monkeypatch.context() as m:
        m.setattr("truthchecker.records.chain.write_whole", lambda *a: (_ for _ in ()).throw(OSError("no room")))
        c.append("experiment", {"i": 1})
        assert "could not be written" in str(c.renew_copy())
    assert c.renew_copy() is None
    assert json.loads((tmp_path / "copy" / "r.json").read_text())["n"] == c.head()[0]


def test_the_copy_is_read_before_the_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Another program adds a row while this one checks. That is no sign of removed rows."""
    c = make(tmp_path)
    other = Chain(tmp_path / "r.db", "test", tmp_path / "copy" / "r.json")
    read = Chain.row
    monkeypatch.setattr(Chain, "row", lambda self, n: (other.append("experiment", {"i": 7}), read(self, n))[1])
    c.verify()  # `row` is called after all rows were read


def test_a_copy_that_cannot_be_written_does_not_double_a_row(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from truthchecker.records import chain

    c = make(tmp_path)
    before = c.head()[0]

    def busy(path: Path, content: bytes) -> None:
        raise FileBusy("in use")

    with monkeypatch.context() as m:
        m.setattr(chain, "write_whole", busy)
        c.append("experiment", {"i": 99})
    assert c.head()[0] == before + 1 and c.copy_problem and "in use" in c.copy_problem
    c.append("experiment", {"i": 100})
    assert c.copy_problem is None
    c.verify()


def test_a_row_changed_while_the_program_runs_is_not_handed_out(tmp_path: Path):
    c = make(tmp_path)
    tamper(c.path, "UPDATE rows SET body='{\"i\":777}' WHERE n=3")
    with pytest.raises(RegistryBroken, match="row 3"):
        c.rows()
    with pytest.raises(RegistryBroken, match="row 3"):
        c.row(3)


def test_a_record_held_by_another_program_is_named(tmp_path: Path):
    c = make(tmp_path)
    c._db.execute("PRAGMA busy_timeout=100")
    other = sqlite3.connect(c.path)
    other.execute("BEGIN IMMEDIATE")
    with pytest.raises(TruthError, match="another program"):
        c.append("experiment", {"i": 1})
    other.rollback()
    other.close()
    c.append("experiment", {"i": 1})


def test_threads_never_mix_their_files(tmp_path: Path):
    import threading

    p, wrong = tmp_path / "x.json", []

    def write(k: int) -> None:
        for _ in range(60):
            write_whole(p, str(k).encode() * 20_000)
            b = read_bytes(p)
            if len(b) != 20_000 or len(set(b)) != 1:
                wrong.append(k)

    threads = [threading.Thread(target=write, args=(k,)) for k in (1, 2, 3)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not wrong and [f.name for f in tmp_path.iterdir()] == ["x.json"]
