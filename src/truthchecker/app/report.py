"""One test as a single file that opens in any browser, also without this program and without the internet."""

from __future__ import annotations

import base64
import html
from datetime import date
from importlib.resources import files

from truthchecker.app.plain import to_json
from truthchecker.app.views import NotThere, Views


def report(views: Views, experiment: str) -> bytes:
    d = views.experiment(experiment)
    if d["result"] is None:
        raise NotThere("this test has no result to save")
    d["trades"] = views.trades(experiment, "walk" if d["result"]["measures"]["trades"]["trades"] else "best")
    web = files("truthchecker.app") / "web"
    font = base64.b64encode((web / "anek.woff2").read_bytes()).decode()
    parts = {
        "title": html.escape(f"{d['plan']['strategy']['title']}, {experiment}"), "date": date.today().isoformat(),
        "css": (web / "app.css").read_text(encoding="utf-8").replace("/anek.woff2", f"data:font/woff2;base64,{font}"),
        "data": to_json(d).decode().replace("<", "\\u003c"),  # nothing in the data can end the script it stands in
        "charts": (web / "charts.js").read_text(encoding="utf-8"), "tests": (web / "tests.js").read_text(encoding="utf-8"),
    }  # fmt: skip
    out = (web / "report.html").read_text(encoding="utf-8")
    head, *rest = out.split("{{")
    return "".join([head, *(parts[x[: x.index("}}")]] + x[x.index("}}") + 2 :] for x in rest)]).encode()


__all__ = ["report"]
