"""Several rules in one account.

Rules with different names often lose on the same days. Here all their signals compete for the same money, and the result is
compared with what each of them did alone. Which rules to put together is a choice made after seeing them, so nothing here is
evidence for a rule.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from truthchecker.evidence.paths import worst_fall
from truthchecker.research.bench import Bench
from truthchecker.research.registry import stored
from truthchecker.trading.engine import COLUMNS, Signals


def merge(parts: Mapping[str, Signals]) -> tuple[Signals, np.ndarray]:
    """All signals in the order of time, and for each the number of the rule it belongs to. Ranks of different rules cannot be
    compared, so chance decides who is served first."""
    owner = np.concatenate([np.full(len(s), k) for k, s in enumerate(parts.values())])
    cols = {c: np.concatenate([getattr(s, c) for s in parts.values()]) for c in COLUMNS}
    order = np.lexsort((owner, cols["stock"], cols["bar"], cols["day"]))
    cols = {c: x[order] for c, x in cols.items()}
    cols["rank"] = np.zeros(len(order))
    return Signals(**cols, chase=min(s.chase for s in parts.values())), owner[order]


def together(bench: Bench, parts: Mapping[str, Signals]) -> dict[str, Any]:
    names = list(parts)
    alone = {k: bench.trade(s) for k, s in parts.items()}
    whole, owner = merge(parts)
    joint = bench.trade(whole)
    x = np.column_stack([alone[k].net for k in names])
    active = x.std(axis=0) > 0
    c = np.full((len(names), len(names)), np.nan)
    if active.any():
        c[np.ix_(active, active)] = np.atleast_2d(np.corrcoef(x[:, active], rowvar=False))
    held = joint.books[0].held(len(joint.net)) / bench.capital
    book, industry = joint.books[0], np.array(bench.t.industry)
    by_industry = {
        k: float(book.value[industry[book.stock] == k].sum() / max(book.value.sum(), 1e-9)) for k in sorted(set(bench.t.industry))
    }
    worst = np.argsort(joint.net)[:5]
    gained = np.bincount(owner[book.signal], weights=book.net, minlength=len(names)) / bench.capital
    return {
        "rules": names, "sessions": len(joint.net), "daily": stored(joint.net),
        "together": {"a_year": float(joint.net.mean() * 250), "largest_fall": worst_fall(joint.net), "most_money_used": joint.most_used,
                     "worst_day": float(joint.net.min()), "trades": len(book)},
        "alone": {k: {"a_year": float(r.net.mean() * 250), "largest_fall": worst_fall(r.net), "worst_day": float(r.net.min())} for k, r in alone.items()},
        "part_of_result": {k: float(g) for k, g in zip(names, gained, strict=True)},
        "correlation": [[None if not np.isfinite(v) else float(v) for v in row] for row in c],
        "days_all_lost": float((x[:, active] < 0).all(axis=1).mean()) if active.any() else 0.0,
        "sum_of_falls": float(sum(worst_fall(r.net) for r in alone.values())),
        "industries": by_industry, "average_money_used": float(held.mean()), "refused": joint.refused,
        "worst_days": [{"day": bench.days[int(d)].isoformat(), "together": float(joint.net[d]),
                        "alone": {k: float(alone[k].net[d]) for k in names}} for d in worst],
    }  # fmt: skip


__all__ = ["merge", "together"]
