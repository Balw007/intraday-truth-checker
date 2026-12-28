"""Answers as JSON that every browser can read."""

from __future__ import annotations

import json
import math
from datetime import date
from typing import Any


def _other(x: Any) -> Any:
    if isinstance(x, date):
        return x.isoformat()
    raise TypeError(f"{type(x).__name__} cannot be sent")


def _finite(x: Any) -> Any:
    """Infinity and "not a number" do not exist in JSON. They become `null`, which pages show as unknown."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    return [_finite(v) for v in x] if isinstance(x, (list, tuple)) else x


def to_json(x: Any) -> bytes:
    try:
        return json.dumps(x, ensure_ascii=False, allow_nan=False, default=_other).encode()
    except ValueError:
        return json.dumps(_finite(x), ensure_ascii=False, allow_nan=False, default=_other).encode()


__all__ = ["to_json"]
