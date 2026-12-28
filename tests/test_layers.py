"""The shape of the program: who may know whom, and what may not be there at all."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "src" / "truthchecker"
LAYERS = ("core", "records", "data", "trading", "rules", "evidence", "research", "live", "app")
FILES = [p for p in sorted(ROOT.rglob("*.py")) if p.relative_to(ROOT).parts[0] in LAYERS]


def imports(path: Path) -> set[str]:
    out = set()
    for n in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            out.add(n.module or "")
    return out


def layer(module: str) -> str:
    parts = module.split(".")
    return parts[1] if parts[0] == "truthchecker" and len(parts) > 1 else ""


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_only_lower_layers_are_used(path: Path):
    mine = LAYERS.index(path.relative_to(ROOT).parts[0])
    for m in imports(path):
        if layer(m) in LAYERS:
            assert LAYERS.index(layer(m)) <= mine, f"{path.name} uses {m}"
    if path.relative_to(ROOT).parts[0] == "evidence":  # statistics know nothing about markets
        assert not {m for m in imports(path) if layer(m) in ("trading", "rules")}


@pytest.mark.parametrize("path", [p for p in FILES if p.parent.name in ("rules", "evidence", "research")], ids=lambda p: p.name)
def test_research_reaches_prices_only_through_the_lock(path: Path):
    """The raw price files hold the locked days in the open. Research never opens them, nor the network."""
    assert not imports(path) & {
        "truthchecker.data.history",
        "truthchecker.data.upstream",
        "requests",
        "urllib.request",
        "socket",
        "sqlite3",
    }


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(ROOT)))
def test_nothing_runs_text_and_nothing_can_send_an_order(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
            assert n.func.id not in {"eval", "exec", "compile", "__import__", "input"}
        if isinstance(n, ast.ExceptHandler):
            assert n.type is not None, "a bare except hides every mistake"
            assert not (len(n.body) == 1 and isinstance(n.body[0], ast.Pass)), "an error is swallowed without a word"
        if isinstance(n, ast.Constant) and isinstance(n.value, str):
            low = n.value.lower()
            assert not any(k in low for k in ("place_order", "/order/", "access_token", "api_secret", "client_secret"))
    assert not imports(path) & {"pickle", "marshal", "importlib", "yaml.unsafe_load"}
