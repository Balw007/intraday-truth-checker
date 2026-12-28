"""The strategy language: short expressions such as `close > top and turnover > 1.5 * usual_turnover(20)`.

Python's own parser turns the text into a tree. Every node must be on a short list, and the tree is worked out by the few
lines below on whole tables (stock x day x bar). Nothing is ever passed to eval, exec, compile or import.

A value is a number or unknown. A condition is yes, no or unknown, and unknown is never taken for yes: `not (close > top)` is
unknown as long as `top` is.
"""

from __future__ import annotations

import ast
import string
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import numpy.typing as npt

from truthchecker.core.errors import RuleError

LANGUAGE_VERSION = 1
MAX_CHARS, MAX_NODES, MAX_DEPTH = 400, 80, 12
NUMBER, CONDITION, COUNT, FIELD = "number", "condition", "count", "price field"
YES, NO, UNKNOWN = 1, 0, -1
Array = npt.NDArray[Any]


@dataclass(frozen=True)
class Function:
    takes: tuple[str, ...]
    gives: str
    about: str
    sessions: Callable[..., int] = lambda *counts: 0  # sessions needed before the first value


class Series(Protocol):
    """Whatever knows the values: prices, indicators, days before."""

    def value(self, name: str) -> Array: ...

    def call(self, name: str, args: list[Any]) -> Array: ...


_ARITHMETIC: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: np.add, ast.Sub: np.subtract, ast.Mult: np.multiply, ast.Div: np.divide,
}  # fmt: skip
_COMPARE: dict[type[ast.cmpop], Callable[[Any, Any], Any]] = {
    ast.Gt: np.greater, ast.GtE: np.greater_equal, ast.Lt: np.less, ast.LtE: np.less_equal,
}  # fmt: skip


ALLOWED = frozenset(string.ascii_letters + string.digits + "_ +-*/().,<>=")


def parse(text: object, where: str) -> ast.expr:
    if isinstance(text, bool) or not isinstance(text, (str, int, float)):
        raise RuleError(f"{where}: expected an expression")
    text = str(text).strip()
    if not text or len(text) > MAX_CHARS:
        raise RuleError(f"{where}: an expression has 1 to {MAX_CHARS} characters")
    odd = sorted(set(text) - ALLOWED)
    if odd:  # among them #, after which the parser would quietly drop the rest
        raise RuleError(f"{where}: the character {odd[0]!r} is not allowed in an expression")
    try:
        tree = ast.parse(text, mode="eval").body
    except (SyntaxError, ValueError, OverflowError, RecursionError, MemoryError):
        raise RuleError(f"{where}: cannot read {text[:60]!r}") from None
    nodes = sum(1 for _ in ast.walk(tree))
    if nodes > MAX_NODES or _depth(tree) > MAX_DEPTH:
        raise RuleError(f"{where}: the expression is too long or nested too deeply; name parts of it under `let`")
    return tree


def _depth(n: ast.AST) -> int:
    return 1 + max((_depth(c) for c in ast.iter_child_nodes(n)), default=0)


@dataclass(frozen=True)
class Names:
    """What an expression may refer to."""

    fields: Mapping[str, str]  # name -> explanation; all are numbers
    prices: frozenset[str]  # fields that are plain bar prices
    functions: Mapping[str, Function]
    params: Mapping[str, float]
    let: Mapping[str, str]  # name -> kind


def check(n: ast.expr, names: Names, where: str) -> str:
    """The kind of an expression. Raises RuleError for anything that is not allowed."""
    if isinstance(n, ast.Constant):
        if type(n.value) in (int, float) and abs(n.value) < 1e12:  # type: ignore[arg-type]
            return NUMBER
        raise RuleError(f"{where}: not a number, or far too large")
    if isinstance(n, ast.Name):
        if n.id in names.let:
            return names.let[n.id]
        if n.id in names.fields or n.id in names.params:
            return NUMBER
        raise RuleError(f"{where}: unknown name {n.id[:30]!r}" + (", it needs (...)" if n.id in names.functions else ""))
    if isinstance(n, ast.BinOp) and type(n.op) in _ARITHMETIC:
        for side in (n.left, n.right):
            _need(side, NUMBER, names, where, "+ - * /")
        return NUMBER
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub):
        _need(n.operand, NUMBER, names, where, "a minus sign")
        return NUMBER
    if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.Not):
        _need(n.operand, CONDITION, names, where, "`not`")
        return CONDITION
    if isinstance(n, ast.BoolOp):
        for v in n.values:
            _need(v, CONDITION, names, where, "`and` and `or`")
        return CONDITION
    if isinstance(n, ast.Compare) and all(type(o) in _COMPARE for o in n.ops):
        for v in (n.left, *n.comparators):
            _need(v, NUMBER, names, where, "a comparison")
        return CONDITION
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords:
        f = names.functions.get(n.func.id)
        if f is None:
            raise RuleError(f"{where}: unknown function {n.func.id[:30]!r}")
        if len(n.args) != len(f.takes):
            raise RuleError(f"{where}: {n.func.id} takes {len(f.takes)} values")
        for a, kind in zip(n.args, f.takes, strict=True):
            if kind == COUNT:
                count(a, names, f"{where}: {n.func.id}")
            elif kind == FIELD:
                if not (isinstance(a, ast.Name) and a.id in names.prices and a.id not in names.let):
                    raise RuleError(f"{where}: {n.func.id} needs one of {', '.join(sorted(names.prices))}")
            else:
                _need(a, kind, names, where, n.func.id)
        return f.gives
    raise RuleError(f"{where}: {type(n).__name__} is not part of the strategy language")


def _need(n: ast.expr, kind: str, names: Names, where: str, who: str) -> None:
    got = check(n, names, where)
    if got != kind:
        raise RuleError(f"{where}: {who} needs a {kind}, got a {got}")


def count(n: ast.expr, names: Names, where: str) -> int:
    """A whole number from 1 to 500, written in the rule or given by a parameter."""
    v: object = None
    if isinstance(n, ast.Constant):
        v = n.value
    elif isinstance(n, ast.Name) and n.id in names.params and n.id not in names.let:
        v = names.params[n.id]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or v != int(v) or not 1 <= v <= 500:
        raise RuleError(f"{where} needs a whole number from 1 to 500")
    return int(v)


def sessions(n: ast.expr, names: Names) -> int:
    """How many sessions before the day an expression looks at."""
    own = 0
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Name):
        f = names.functions[n.func.id]
        own = f.sessions(*(count(a, names, "") for a, k in zip(n.args, f.takes, strict=True) if k == COUNT))
    elif isinstance(n, ast.Name) and n.id in ("before", "prev_high", "prev_low"):
        own = 1
    return max([own, *(sessions(c, names) for c in ast.iter_child_nodes(n) if isinstance(c, ast.expr))])


def work_out(n: ast.expr, s: Series, names: Names, let: Mapping[str, Array]) -> Array:
    """Numbers as floats with NaN for unknown, conditions as small whole numbers YES, NO, UNKNOWN."""
    with np.errstate(all="ignore"):
        return _value(n, s, names, let)


def _value(n: ast.expr, s: Series, names: Names, let: Mapping[str, Array]) -> Array:
    if isinstance(n, ast.Constant):
        return np.asarray(float(n.value))  # type: ignore[arg-type]
    if isinstance(n, ast.Name):
        if n.id in let:
            return let[n.id]
        return np.asarray(names.params[n.id]) if n.id in names.params else s.value(n.id)
    if isinstance(n, ast.BinOp):
        x = _ARITHMETIC[type(n.op)](_value(n.left, s, names, let), _value(n.right, s, names, let))
        return np.where(np.isfinite(x), x, np.nan)
    if isinstance(n, ast.UnaryOp):
        v = _value(n.operand, s, names, let)
        return -v if isinstance(n.op, ast.USub) else np.where(v == UNKNOWN, UNKNOWN, 1 - v).astype(np.int8)
    if isinstance(n, ast.BoolOp):
        parts = [_value(v, s, names, let) for v in n.values]
        out = parts[0]
        for v in parts[1:]:
            out = _both(out, v) if isinstance(n.op, ast.And) else _either(out, v)
        return out
    if isinstance(n, ast.Compare):
        values = [_value(v, s, names, let) for v in (n.left, *n.comparators)]
        out = np.asarray(YES, np.int8)
        for a, op, b in zip(values, n.ops, values[1:], strict=False):
            out = _both(out, np.where(np.isnan(a) | np.isnan(b), UNKNOWN, _COMPARE[type(op)](a, b)))
        return out
    assert isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    args: list[Any] = []
    for part, kind in zip(n.args, names.functions[n.func.id].takes, strict=True):
        if kind == COUNT:
            args.append(count(part, names, n.func.id))
        elif kind == FIELD:
            assert isinstance(part, ast.Name)
            args.append(part.id)
        else:
            args.append(_value(part, s, names, let))
    return s.call(n.func.id, args)


def _both(a: Array, b: Array) -> Array:
    return np.where((a == NO) | (b == NO), NO, np.where((a == UNKNOWN) | (b == UNKNOWN), UNKNOWN, YES)).astype(np.int8)


def _either(a: Array, b: Array) -> Array:
    return np.where((a == YES) | (b == YES), YES, np.where((a == UNKNOWN) | (b == UNKNOWN), UNKNOWN, NO)).astype(np.int8)


def used_names(n: ast.expr) -> set[str]:
    return {c.id for c in ast.walk(n) if isinstance(c, ast.Name)}
