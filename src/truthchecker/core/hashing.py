"""Fingerprints. The same content gives the same fingerprint on every computer."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from collections.abc import Mapping
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import numpy as np


def _plain(x: object) -> object:
    """Only types with one clear way of writing them. Anything else is refused rather than guessed."""
    if x is None or isinstance(x, (str, bool, int)):
        return x
    if isinstance(x, (float, np.floating)):
        v = float(x)
        if not math.isfinite(v):
            raise ValueError("a fingerprint cannot be made from an infinite or missing number")
        return int(v) if v.is_integer() and abs(v) < 2**53 else v
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, Decimal):
        return str(x.normalize())
    if isinstance(x, (datetime, date)):
        return x.isoformat()
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return {f.name: _plain(getattr(x, f.name)) for f in dataclasses.fields(x)}
    if isinstance(x, Mapping):
        return {str(_plain(k)): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, (set, frozenset)):
        return sorted((_plain(v) for v in x), key=repr)
    if isinstance(x, np.ndarray):
        return [_plain(v) for v in x.tolist()]
    raise TypeError(f"cannot make a fingerprint from {type(x).__name__}")


def canonical(x: object) -> str:
    """One fixed way of writing a value as text."""
    return json.dumps(_plain(x), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(x: object) -> str:
    return hashlib.sha256(canonical(x).encode()).hexdigest()


def digest_arrays(arrays: Mapping[str, np.ndarray]) -> str:
    """Over the numbers, not over a file format. Order of the names does not matter, shape and type do."""
    h = hashlib.sha256()
    for name in sorted(arrays):
        a = np.ascontiguousarray(arrays[name])
        a = a.astype(a.dtype.newbyteorder("<"), copy=False)
        h.update(f"{name}|{a.dtype.str}|{a.shape}|".encode())
        h.update(a.tobytes())
    return h.hexdigest()


def digest_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest_text(path: Path) -> str:
    """Of a settings file. Windows and Linux line ends count as the same."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def digest_tree(root: Path, suffixes: tuple[str, ...] = (".py", ".yaml")) -> str:
    """Over all program and settings files below a folder. Windows and Linux line ends count as the same."""
    h = hashlib.sha256()
    for p in sorted(root.rglob("*"), key=lambda p: p.relative_to(root).as_posix()):
        if p.is_file() and p.suffix in suffixes and "__pycache__" not in p.parts:
            h.update(p.relative_to(root).as_posix().encode() + b"\0")
            h.update(p.read_bytes().replace(b"\r\n", b"\n") + b"\0")
    return h.hexdigest()
