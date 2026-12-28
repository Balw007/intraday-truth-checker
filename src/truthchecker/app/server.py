"""The pages, served to this PC only.

The server listens on 127.0.0.1, so no other computer reaches it. A web page from the internet that is open in the same browser could
still try to talk to it. Therefore every request must name this address as its host, and everything that changes something must come
from these pages themselves, as JSON.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from dataclasses import replace
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from typing import Any
from urllib.parse import parse_qs, urlsplit

from truthchecker import __version__
from truthchecker.app.jobs import Jobs
from truthchecker.app.place import save_choices
from truthchecker.app.plain import to_json
from truthchecker.app.report import report
from truthchecker.app.views import NotThere, Views, check_text
from truthchecker.app.workspace import Workspace
from truthchecker.core.errors import TruthError
from truthchecker.live.runner import Board
from truthchecker.records.files import write_whole
from truthchecker.trading.charges import load_charges

log = logging.getLogger("pages")
MOST = 100_000  # bytes of one request
SHOWN = {
    "app.css": "text/css; charset=utf-8", "app.js": "text/javascript; charset=utf-8", "charts.js": "text/javascript; charset=utf-8",
    "tests.js": "text/javascript; charset=utf-8", "icon.svg": "image/svg+xml", "anek.woff2": "font/woff2",
}  # fmt: skip
HEADERS = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self' data:; "
    "connect-src 'self'; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer", "Cache-Control": "no-store", "Cross-Origin-Resource-Policy": "same-origin",
}  # fmt: skip


class Refused(TruthError):
    """A request that these pages would never send."""


class Pages:
    """What can be asked for, apart from how it travels."""

    def __init__(
        self, ws: Workspace, jobs: Jobs, board: Board, chart: Callable[[str], dict[str, Any]] = lambda symbol: {"shares": []}
    ):
        self.ws, self.jobs, self.board, self.views, self.chart = ws, jobs, board, Views(ws), chart

    def read(self, path: str, query: dict[str, list[str]]) -> Any:
        v = self.views
        plain: dict[str, Callable[[], Any]] = {
            "state": self.state, "overview": v.overview, "experiments": v.experiments, "strategies": v.strategies, "data": v.data,
            "records": v.records, "journal": v.journal, "settings": v.settings, "job": self.jobs.now,
        }  # fmt: skip
        if path in plain:
            return plain[path]()
        if path == "compare":
            return v.compare([x for x in query.get("ids", [""])[0].split(",") if x])
        if path == "chart":
            return self.chart(query.get("stock", [""])[0])
        if path == "costs":
            return v.costs(*_order(query))
        if m := re.fullmatch(r"experiment/(E[0-9a-f]{10})", path):
            return v.experiment(m[1])
        if m := re.fullmatch(r"trades/(E[0-9a-f]{10})/(walk|best)", path):
            return v.trades(m[1], m[2])
        if m := re.fullmatch(r"day/(\d{4}-\d\d-\d\d)", path):
            return v.day(m[1])
        raise NotThere("there is no such page")

    def state(self) -> dict[str, Any]:
        return {"version": __version__, "practice": self.ws.place.practice, "replay": self.ws.place.replay, "today": self.board.read(), "job": self.jobs.now(),
                "date": date.today().isoformat(), "broker": self.ws.choices.broker}  # fmt: skip

    def change(self, path: str, body: dict[str, Any]) -> Any:
        """Everything that writes something. Heavy work goes to a process of its own."""
        if path == "cancel":
            self.jobs.cancel()
            return self.jobs.now()
        if path == "settings":
            return self._settings(body)
        if path == "check":
            return check_text(_text(body, "text"))
        if self.ws.place.practice:
            raise Refused("this is a practice day; tests are done in the real program")
        if path == "save":
            return self._save(_text(body, "text"))
        if path == "test":
            return self.jobs.start(
                "test", _id(body, "strategy"), _text(body, "note", "")[:300], "again" if body.get("again") else ""
            )
        if path in ("look",):
            return self.jobs.start(path, _experiment(body))
        if path in ("joint", "holdout", "plan_ahead"):
            names = body.get("experiments")
            if not isinstance(names, list) or not 1 <= len(names) <= 6:
                raise Refused("name one to six experiments")
            if path != "joint" and body.get("sure") != "yes, once":
                raise Refused("this can be done only once, so it has to be confirmed")
            return self.jobs.start(path, *(_experiment({"experiment": n}) for n in names))
        if path == "prices":
            mode = _text(body, "mode", "")
            if mode not in ("", "all", "minutes"):
                raise Refused("there is no such way to download")
            return self.jobs.start("prices", mode)
        if path in ("selfcheck", "verify", "end_ahead"):
            return self.jobs.start(path)
        raise NotThere("there is no such thing to do")

    def _settings(self, body: dict[str, Any]) -> Any:
        now, known = self.ws.choices, self.ws.shelf().good
        broker = _text(body, "broker", now.broker)
        load_charges(self.ws.place.config, broker)  # refuses an unknown name
        follow = body.get("follow", list(now.follow))
        if not isinstance(follow, list) or not all(isinstance(f, str) and f in known for f in follow):
            raise Refused("an unknown strategy cannot be followed")
        save_choices(self.ws.place.config, replace(now, broker=broker, follow=tuple(follow)))
        return self.views.settings()

    def _save(self, text: str) -> Any:
        """A strategy of the owner. An id that exists already gets the new text; tests of the old text stay on record."""
        s = check_text(text)
        if re.fullmatch(r"con|prn|aux|nul|com\d|lpt\d", s["id"]):
            raise Refused("Windows keeps this name for itself; take another id")
        write_whole(self.ws.place.own / f"{s['id']}.yaml", text.replace("\r\n", "\n").encode())
        return s


def _order(query: dict[str, list[str]]) -> tuple[float, int, str, str]:
    """An order from the address of a question. Anything that is not one is refused."""
    q = {k: v[0] for k, v in query.items()}
    price, shares, broker = q.get("price", "1000"), q.get("shares", "50"), q.get("broker", "")
    if (
        not re.fullmatch(r"\d{1,6}(\.\d{1,2})?", price)
        or not re.fullmatch(r"\d{1,7}", shares)
        or not re.fullmatch(r"[a-z]{0,20}", broker)
    ):
        raise Refused("this is not an order")
    return float(price), int(shares), q.get("side", "buy"), broker


def _text(body: dict[str, Any], name: str, otherwise: str | None = None) -> str:
    x = body.get(name, otherwise)
    if not isinstance(x, str):
        raise Refused(f"{name} must be a text")
    return x


def _id(body: dict[str, Any], name: str) -> str:
    x = _text(body, name)
    if not re.fullmatch(r"[a-z][a-z0-9_]{2,40}", x):
        raise Refused(f"{name} is not a name")
    return x


def _experiment(body: dict[str, Any]) -> str:
    x = _text(body, "experiment")
    if not re.fullmatch(r"E[0-9a-f]{10}", x):
        raise Refused("this is not the number of an experiment")
    return x


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False  # on Windows two programs could otherwise share the port without noticing

    def __init__(self, port: int, pages: Pages):
        super().__init__(("127.0.0.1", port), Handler)
        self.pages = pages
        self.hosts = {f"127.0.0.1:{self.server_port}", f"localhost:{self.server_port}"}

    @property
    def address(self) -> str:
        return f"http://127.0.0.1:{self.server_port}/"


class Handler(BaseHTTPRequestHandler):
    server: Server
    server_version, sys_version = "TruthChecker", ""
    protocol_version = "HTTP/1.1"
    timeout = 60

    # --- answers ---------------------------------------------------------------------------------

    def _send(self, code: int, kind: str, content: bytes, name: str = "") -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(content)))
        for k, v in HEADERS.items():
            self.send_header(k, v)
        if name:
            self.send_header("Content-Disposition", f'attachment; filename="{name}"')
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(content)

    def _json(self, x: Any, code: int = 200) -> None:
        self._send(code, "application/json; charset=utf-8", to_json(x))

    def _answer(self, work: Callable[[], None]) -> None:
        """Errors the program raises on purpose are told in their own words, all others are logged."""
        try:
            if self.headers.get("Host") not in self.server.hosts:
                raise Refused("this address is only for pages on this PC")
            if self.headers.get("Sec-Fetch-Site", "none") not in ("same-origin", "none") and self.path != "/":
                raise Refused("this did not come from the pages of this program")
            work()
        except NotThere as exc:
            self._json({"error": str(exc)}, 404)
        except Refused as exc:
            self._json({"error": str(exc)}, 403)
        except TruthError as exc:
            self._json({"error": str(exc)}, 409)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True  # the browser went away
        except Exception:
            log.exception("%s %s", self.command, self.path)
            self._json({"error": "Something unexpected happened. It is in logs/truthchecker.log."}, 500)

    # --- requests --------------------------------------------------------------------------------

    def do_GET(self) -> None:
        self._answer(self._get)

    do_HEAD = do_GET

    def _get(self) -> None:
        url = urlsplit(self.path)
        path, pages = url.path, self.server.pages
        if path in ("/", "/index.html"):
            self._send(200, "text/html; charset=utf-8", web("index.html"))
        elif path[1:] in SHOWN:
            self._send(200, SHOWN[path[1:]], web(path[1:]))
        elif path.startswith("/api/"):
            self._json(pages.read(path[5:], parse_qs(url.query)))
        elif m := re.fullmatch(r"/files/(E[0-9a-f]{10})/(trades_[a-z_]{4,20}\.csv)", path):
            self._send(200, "text/csv; charset=utf-8", pages.views.file(m[1], m[2]), f"{m[1]}_{m[2]}")
        elif m := re.fullmatch(r"/report/(E[0-9a-f]{10})\.html", path):
            self._send(200, "text/html; charset=utf-8", report(pages.views, m[1]), f"report_{m[1]}.html")
        else:
            raise NotThere("there is no such page")

    def do_POST(self) -> None:
        self._answer(self._post)

    def _post(self) -> None:
        length = self.headers.get("Content-Length", "")
        if not (length.isascii() and length.isdigit()) or int(length) > MOST:
            self.close_connection = True
            raise Refused("the request is too large or its size is not given")
        raw = self.rfile.read(int(length))
        if self.headers.get("Origin") not in {f"http://{h}" for h in self.server.hosts}:
            raise Refused("this did not come from the pages of this program")
        if (self.headers.get("Content-Type") or "").split(";")[0].strip().lower() != "application/json":
            raise Refused("only JSON is accepted")
        try:
            body = json.loads(raw)
        except (ValueError, RecursionError):
            raise Refused("this is not JSON") from None
        path = urlsplit(self.path).path
        if not isinstance(body, dict) or not path.startswith("/do/"):
            raise NotThere("there is no such thing to do")
        self._json(self.server.pages.change(path[4:], body))

    def log_message(self, format: str, *args: Any) -> None:
        log.debug(format, *args)


def web(name: str) -> bytes:
    return (files("truthchecker.app") / "web" / name).read_bytes()


__all__ = ["Pages", "Refused", "Server", "web"]
