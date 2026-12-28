"""An append-only table. Each row holds the hash of the row before it, so a changed, removed or inserted row is noticed.

A second copy of the newest hash and of the counts is kept outside the folder. The row is written first and the copy after
it, so after a crash the copy may be one step behind: it only has to be somewhere in the chain. If the copy is gone, for example
on another computer, that goes on record too. This shows tampering. It cannot prevent it, and it cannot show what was never written.

The copy belongs to the record, not to the folder: its name is made from the first row (`copy_for`). So a folder that was moved goes
on, and if a folder was copied, only one of the two records can go on.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from truthchecker.core.errors import RegistryBroken, TruthError
from truthchecker.core.hashing import canonical
from truthchecker.records.files import FileBusy, patiently, write_whole

START = "0" * 64
COPY_GONE = "second copy started again"
_SCHEMA = """
CREATE TABLE IF NOT EXISTS rows (
    n INTEGER PRIMARY KEY,
    at TEXT NOT NULL,
    kind TEXT NOT NULL,
    body TEXT NOT NULL,
    prev TEXT NOT NULL,
    hash TEXT NOT NULL UNIQUE
);
CREATE TRIGGER IF NOT EXISTS rows_no_update BEFORE UPDATE ON rows
BEGIN SELECT RAISE(ABORT, 'rows are never changed'); END;
CREATE TRIGGER IF NOT EXISTS rows_no_delete BEFORE DELETE ON rows
BEGIN SELECT RAISE(ABORT, 'rows are never removed'); END;
CREATE TRIGGER IF NOT EXISTS rows_in_order BEFORE INSERT ON rows
WHEN NEW.n != COALESCE((SELECT MAX(n) FROM rows), 0) + 1
BEGIN SELECT RAISE(ABORT, 'rows are only added at the end'); END;
"""


class RecordNotWritten(TruthError):
    """The disk is full or cannot be written."""


@dataclass(frozen=True)
class Row:
    n: int
    at: str
    kind: str
    body: dict[str, Any]
    hash: str


def _hash(n: int, at: str, kind: str, body: str, prev: str) -> str:
    return hashlib.sha256("\n".join((str(n), at, kind, body, prev)).encode()).hexdigest()


class Chain:
    """`name` ties the file to its purpose, so that a demo record can never be mistaken for the real one."""

    def __init__(
        self,
        path: Path,
        name: str,
        copy: Path | None = None,
        now: Callable[[], datetime] | None = None,
        about: Callable[[], Mapping[str, Any]] | None = None,
    ):
        """`about`: what else the second copy should say, for other records on the same PC."""
        self.path, self.name, self.copy, self._about = path, name, copy, about
        self.copy_problem: str | None = None  # why the second copy could not be written the last time
        self._now = now or (lambda: datetime.now(UTC))
        new = not path.exists()
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._db = sqlite3.connect(path, timeout=30, isolation_level=None)
            self._db.execute("PRAGMA synchronous=FULL")
            self._db.executescript(_SCHEMA)
        except sqlite3.DatabaseError as exc:
            raise RegistryBroken(f"{path.name} cannot be read ({exc})") from None
        if new or self.head()[0] == 0:
            if self._copied() is not None:
                raise RegistryBroken(f"{path.name} is new, but its second copy knows an earlier one. Put the old file back.")
            self.append("opened", {"name": name})
        self.verify()
        before = self.head()[0]
        if copy is not None and not copy.exists():
            if before > 1:
                self.append(COPY_GONE, {"rows_before": before})
            else:
                self._write_copy()

    @classmethod
    def look(cls, path: Path, name: str) -> Chain:
        """Only for reading, from any thread and while another program writes. Every row that is read is compared with its own hash;
        the order of all rows is checked by the program that writes."""
        self = cls.__new__(cls)
        self.path, self.name, self.copy, self.copy_problem, self._about = path, name, None, None, None
        if not path.exists():
            raise RegistryBroken(f"{path.name} is not there")
        self._db = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True, timeout=30, isolation_level=None)
        return self

    # --- writing ---------------------------------------------------------------------------------

    def append(self, kind: str, body: Mapping[str, Any]) -> Row:
        return self.append_all([(kind, body)])[0]

    def append_all(self, items: Iterable[tuple[str, Mapping[str, Any]]]) -> list[Row]:
        """All rows or none."""
        out = []
        try:
            self._db.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            raise FileBusy(f"{self.path.name} is being written by another program ({exc})") from None
        try:
            n, prev = self.head()
            for kind, body in items:
                n += 1
                text, at = canonical(body), self._now().astimezone(UTC).isoformat(timespec="milliseconds")
                h = _hash(n, at, kind, text, prev)
                self._db.execute("INSERT INTO rows VALUES (?,?,?,?,?,?)", (n, at, kind, text, prev, h))
                out.append(Row(n, at, kind, json.loads(text), h))
                prev = h
            self._db.execute("COMMIT")
        except BaseException as exc:
            with contextlib.suppress(sqlite3.Error):  # after some errors, such as a full disk, SQLite has done this already
                self._db.execute("ROLLBACK")
            if isinstance(exc, sqlite3.OperationalError):
                raise RecordNotWritten(f"{self.path.name} could not be written, nothing was added: {exc}") from None
            raise
        self._write_copy()
        return out

    # --- reading ---------------------------------------------------------------------------------

    def head(self) -> tuple[int, str]:
        r = self._db.execute("SELECT n, hash FROM rows ORDER BY n DESC LIMIT 1").fetchone()
        return (int(r[0]), str(r[1])) if r else (0, START)

    def rows(self, *kinds: str, since: int = 0) -> list[Row]:
        q = "SELECT n, at, kind, body, prev, hash FROM rows WHERE n >= ?"
        if kinds:
            q += f" AND kind IN ({','.join('?' * len(kinds))})"
        return [self._read(r) for r in self._db.execute(q + " ORDER BY n", (since, *kinds))]

    def row(self, n: int) -> Row | None:
        r = self._db.execute("SELECT n, at, kind, body, prev, hash FROM rows WHERE n=?", (n,)).fetchone()
        return self._read(r) if r else None

    def _read(self, r: tuple[Any, ...]) -> Row:
        """No row is handed out that does not match its own hash."""
        n, at, kind, body, prev, h = r
        if _hash(n, at, kind, body, prev) != h:
            raise RegistryBroken(f"{self.path.name}: row {n} was changed")
        return Row(int(n), at, kind, json.loads(body), h)

    def counts(self) -> dict[str, int]:
        return dict(Counter(str(k) for (k,) in self._db.execute("SELECT kind FROM rows")))

    # --- checking --------------------------------------------------------------------------------

    def verify(self) -> None:
        """Raises RegistryBroken if a row was changed, removed or added by hand, or the file is not the one it was."""
        copied = self._copied()  # read first: another program may add rows meanwhile, and the copy must not be ahead of them
        prev, expected = START, 1
        hashes = {}
        try:
            found = self._db.execute("SELECT n, at, kind, body, prev, hash FROM rows ORDER BY n")
            for n, at, kind, body, before, h in found:
                if n != expected or before != prev or _hash(n, at, kind, body, before) != h:
                    raise RegistryBroken(f"{self.path.name}: row {expected} was changed or removed")
                hashes[n] = prev = h
                expected += 1
        except sqlite3.DatabaseError as exc:
            raise RegistryBroken(f"{self.path.name} is damaged ({exc})") from None
        first = self.row(1)
        if first is None or first.kind != "opened" or first.body.get("name") != self.name:
            raise RegistryBroken(f"{self.path.name} is not the record '{self.name}'")
        if copied is not None and hashes.get(int(copied["n"])) != copied["hash"]:
            why = (
                "Rows were removed, or an older file was put back. If the newer one is lost, make an empty file named "
                f"{self.path.stem}.go_on in the folder {self.path.parent.name}; what was tried and used up still counts."
            )
            if copied["path"] not in ("", str(self.path.resolve())):
                why = f"It goes on in {copied['path']}. Work there, or copy that file here, but only one of the two can go on."
            raise RegistryBroken(
                f"{self.path.name} does not contain the newest row its second copy knows (row {copied['n']}). {why}"
            )

    def _copied(self) -> dict[str, Any] | None:
        if self.copy is None or not self.copy.exists():
            return None
        try:
            d = json.loads(patiently(self.copy.read_text, self.copy.name))
            return {"n": int(d["n"]), "hash": str(d["hash"]), "counts": dict(d["counts"]), "path": str(d.get("path", ""))}
        except (ValueError, KeyError, TypeError):
            raise RegistryBroken(f"the second copy {self.copy.name} is damaged") from None

    def renew_copy(self) -> str | None:
        """Write the second copy now. Returns why it could not be done."""
        self._write_copy()
        return self.copy_problem

    def _write_copy(self) -> None:
        """The row is safe already, so a copy that cannot be written is no reason to fail. It is tried again with the next row."""
        if self.copy is None:
            return
        n, h = self.head()
        try:
            about = {"name": self.name, "path": str(self.path.resolve()), **(self._about() if self._about else {})}
            write_whole(self.copy, json.dumps({"n": n, "hash": h, "counts": self.counts(), **about}).encode())
            self.copy_problem = None
        except (OSError, TruthError) as exc:
            self.copy_problem = f"the second copy of {self.path.name} could not be written: {exc}"

    # --- keeping ---------------------------------------------------------------------------------

    def back_up(self, folder: Path, day: date, keep: int = 10) -> Path:
        """One copy a day, made by SQLite itself so that it is consistent."""
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{self.path.stem}_{day:%Y%m%d}.db"
        tmp = target.with_suffix(".tmp")
        out = sqlite3.connect(tmp)
        try:
            self._db.backup(out)
        finally:
            out.close()
        patiently(lambda: tmp.replace(target), target.name)
        for old in sorted(folder.glob(f"{self.path.stem}_????????.db"))[:-keep]:
            old.unlink()
        return target

    def close(self) -> None:
        self._db.close()


def copy_name(path: Path, name: str, folder: Path) -> Path:
    """Where the second copy of a record lies that is there."""
    c = Chain.look(path, name)
    first = c.row(1)
    c.close()
    if first is None:
        raise RegistryBroken(f"{path.name} is empty")
    return folder / f"{path.stem}_{first.hash[:16]}.json"


def copy_for(path: Path, name: str, folder: Path) -> Path:
    """The same, for writing. A record that is not there yet is begun, unless a copy knows that this file existed.

    A lost record, or a backup that is older than its copy, is refused until the owner says that he means it, with a file named
    `<record>.go_on` beside it. The old copy is then kept under another name. What was tried and used up stays known through it, so
    that losing a record is no way to a fresh start."""
    wishes = sorted(path.parent.glob(f"{path.stem}.go_on*"))
    how = f"If it is lost, make an empty file named {path.stem}.go_on in the folder {path.parent.name}; what was tried and used up still counts."
    if not path.exists():
        for p in sorted(folder.glob(f"{path.stem}_*.json")):
            if read_copy(p).get("path") == str(path.resolve()):
                if not wishes:
                    raise RegistryBroken(
                        f"{path.name} is gone, but its second copy knows it. Put it back from the folder backup. {how}"
                    )
                _set_aside(p)
        Chain(path, name).close()
    copy = copy_name(path, name, folder)
    if wishes and copy.exists():
        _set_aside(copy)
    for w in wishes:
        w.unlink()
    return copy


def _set_aside(copy: Path) -> None:
    d = read_copy(copy)
    write_whole(
        copy.with_name(f"{copy.stem.split('_')[0]}_lost{d.get('hash', '')[:16]}.json"),
        json.dumps({**d, "path": "a lost record"}).encode(),
    )
    copy.unlink()


def read_copy(path: Path) -> dict[str, Any]:
    """The second copy of some record on this PC. A damaged one says nothing."""
    try:
        d = json.loads(patiently(lambda: path.read_text(encoding="utf-8"), path.name))
    except (ValueError, OSError):
        return {}
    return d if isinstance(d, dict) else {}
