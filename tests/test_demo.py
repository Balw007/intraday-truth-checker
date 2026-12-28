"""The demo is public, so nothing in it may come from the price service."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from truthchecker.core.universe import load_universe

DEMO = Path(__file__).resolve().parents[1] / "docs" / "demo" / "index.html"


@pytest.fixture(scope="module")
def data() -> dict[str, Any]:
    found = re.search(r'<script type="application/json" id="data">(.*?)</script>', DEMO.read_text(encoding="utf-8"), re.S)
    assert found is not None
    return dict(json.loads(found[1]))


def test_the_live_part_is_invented(data: dict[str, Any], config: Path):
    real = set(load_universe(config / "stocks.yaml").stocks)
    assert len(data["shares"]) == 12 and all(re.fullmatch("SHARE [A-L]", s) for s in data["shares"])
    live = json.dumps({k: v for k, v in data.items() if k != "pages"})
    assert not [s for s in real if f'"{s}"' in live]


def test_real_trades_are_told_without_prices(data: dict[str, Any]):
    trades = [v for k, v in data["pages"].items() if k.startswith("trades/")]
    assert trades
    for t in trades:
        assert t["columns"] == ["stock", "side", "reason", "net", "net bps of value"] and t["closed"]
        assert all(len(r) == 5 for r in t["rows"])


def test_nothing_is_loaded_from_elsewhere():
    text = DEMO.read_text(encoding="utf-8")
    assert "default-src 'none'" in text and not re.search(r'(src|href)="https?://', text)
    assert "invented" in text and str(Path.home()) not in text and "/home/" not in text
