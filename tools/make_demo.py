"""Makes the online demo: the real pages in one file, with recorded answers. Usage: make_demo.py FOLDER_OF_THE_PROGRAM OUT.html

The live part is an invented day of an invented exchange. The test results are those on record in the folder. Prices from the price service
may not be passed on, so single trades are left out and only their shares, reasons and results remain.
"""

from __future__ import annotations

import base64
import json
import sys
import tempfile
import time
from importlib.resources import files
from pathlib import Path
from shutil import copytree
from typing import Any

from truthchecker.app.follow import practice
from truthchecker.app.place import Choices, Place, save_choices
from truthchecker.app.plain import to_json
from truthchecker.app.views import Views
from truthchecker.app.workspace import Workspace

HIDDEN = ("new", "compare", "costs", "data", "records", "settings", "fills")  # pages that need the program
OPEN = ("stock", "side", "reason", "net", "net bps of value")  # what may be told of a real trade
DAY = "2026-12-28"
SEED = 7  # taken as it came, not chosen for a nice result


def invented_day(config: Path) -> dict[str, Any]:
    """One whole day of the live part, with what every account showed after each bar."""
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        copytree(config, root / "config")
        ws = Workspace(Place(root, practice=True))
        save_choices(root / "config", Choices(follow=tuple(ws.shelf().good)))
        ws = Workspace(Place(root, practice=True))
        f, seen = practice(ws, speed=float("inf"), seed=SEED), {}
        show = f.board.show

        def keep(**changes: Any) -> None:
            show(**changes)
            if "accounts" in changes:
                seen[changes["bars"]] = [
                    {k: a[k] for k in ("id", "held", "net", "open_now")} | {"trades": len(a["trades"])}
                    for a in changes["accounts"]
                ]

        f.board.show = keep  # type: ignore[method-assign]
        f.start()
        end = time.time() + 900
        while "is over" not in f.board.read()["status"]:
            if time.time() > end:
                raise SystemExit(f"the invented day did not end: {f.board.read()['status']}")
            time.sleep(0.2)
        views, state = Views(ws), f.board.read()
        assert f.runner is not None
        shares = {s: f.chart(s)["bars"] for s in f.runner.symbols}
        f.close()
        f.join(10)
        out = {
            "day": views.day(state["day"]), "journal": views.journal(), "shares": shares, "following": state.get("following", []),
            "bars_done": [seen[k] for k in range(1, 76)],
        }  # fmt: skip
    names = {s: f"SHARE {chr(65 + k)}" for k, s in enumerate(sorted(shares))}
    text = to_json(out).decode()
    for old, new in names.items():
        text = text.replace(f'"{old}"', f'"{new}"')
    return dict(json.loads(text.replace(state["day"], DAY)))


def results(root: Path) -> dict[str, Any]:
    """The pages about tests, without any price."""
    v = Views(Workspace(Place(root)))
    overview, tests = v.overview(), v.experiments()
    newest = {s["test"]["id"] for s in overview["strategies"] if s["test"]}
    tests = [t for t in tests if t["id"] in newest]
    pages = {"overview": {**overview, "tests": len(tests)}, "experiments": tests, "records": v.records()}
    for t in tests:
        pages[f"experiment/{t['id']}"] = v.experiment(t["id"])
        for which in ("walk", "best"):
            x = v.trades(t["id"], which)
            at = [x["columns"].index(c) for c in OPEN]
            rows = [[r[at[0]], r[at[1]], r[at[2]], str(round(float(r[at[3]]))), str(round(float(r[at[4]])))] for r in x["rows"]]
            pages[f"trades/{t['id']}/{which}"] = {**x, "columns": list(OPEN), "rows": rows, "closed": True}
    return pages


def page(day: dict[str, Any], pages: dict[str, Any]) -> bytes:
    web, here = files("truthchecker.app") / "web", Path(__file__).parent
    font = base64.b64encode((web / "anek.woff2").read_bytes()).decode()
    icon = base64.b64encode((web / "icon.svg").read_bytes()).decode()
    css = (web / "app.css").read_text(encoding="utf-8").replace("/anek.woff2", f"data:font/woff2;base64,{font}")
    css += "".join(f'nav li:has(a[data-page="{k}"]) {{ display: none; }}\n' for k in HIDDEN)
    css += 'a[href^="/report/"], a[href^="/files/"] { display: none; }\n'
    state = {"version": "demo", "practice": True, "replay": False, "job": {"state": "idle"}, "date": DAY, "broker": "unknown"}
    data = to_json({**day, "pages": pages, "state": state}).decode().replace("<", "\\u003c")
    html = (web / "index.html").read_text(encoding="utf-8")
    safe = "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; font-src data:; img-src data:"
    html = html.replace(
        '<meta charset="utf-8">', f'<meta charset="utf-8">\n<meta http-equiv="Content-Security-Policy" content="{safe}">'
    )
    html = html.replace("<title>Intraday Truth Checker</title>", "<title>Intraday Truth Checker, demo</title>")
    html = html.replace('href="/icon.svg"', f'href="data:image/svg+xml;base64,{icon}"')
    html = html.replace('<link rel="stylesheet" href="/app.css">', f"<style>{css}</style>")
    for name in ("charts", "tests", "app"):
        html = html.replace(f'<script src="/{name}.js" defer></script>\n', "")
    code = [(web / "charts.js"), (web / "tests.js"), here / "demo.js", (web / "app.js")]
    scripts = "".join(f"<script>{x.read_text(encoding='utf-8')}</script>\n" for x in code)
    return html.replace("</body>", f'<script type="application/json" id="data">{data}</script>\n{scripts}</body>').encode()


def main(root: str, out: str) -> None:
    folder = Path(root).resolve()
    Path(out).write_bytes(page(invented_day(folder / "config"), results(folder)))
    print(f"{out}: {Path(out).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main(*sys.argv[1:])
