"""Reads settings files strictly: nothing unknown, nothing missing, nothing of the wrong type."""

from __future__ import annotations

import dataclasses
import types
import typing
from collections.abc import Hashable, Mapping
from datetime import date, time
from pathlib import Path
from typing import Any, NewType, TypeVar

import yaml

from truthchecker.core.errors import ConfigError

T = TypeVar("T")
Clock = NewType("Clock", int)  # a time of day, written "HH:MM" in the file, kept as minutes since midnight
MAX_BYTES = 2_000_000


class _Loader(yaml.SafeLoader):
    """Plain data only, and no key twice."""


def _mapping(loader: _Loader, node: yaml.MappingNode, deep: bool = False) -> dict[Hashable, Any]:
    seen: set[Hashable] = set()
    for key_node, _ in node.value:
        key = loader.construct_object(key_node, deep=True)
        if not isinstance(key, Hashable):
            raise ConfigError(f"line {key_node.start_mark.line + 1}: this cannot be a name")
        if key in seen:
            raise ConfigError(f"line {key_node.start_mark.line + 1}: {key!r} is there twice")
        seen.add(key)
    return dict(yaml.SafeLoader.construct_mapping(loader, node, deep=deep))


def _construct(loader: Any, node: Any) -> dict[Hashable, Any]:
    return _mapping(loader, node, True)


_Loader.add_constructor(yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _construct)


def parse_yaml(text: str, where: str) -> dict[str, Any]:
    if len(text) > MAX_BYTES:
        raise ConfigError(f"{where}: the file is too large")
    if "&" in text and any(isinstance(t, (yaml.AliasToken, yaml.AnchorToken)) for t in _tokens(text, where)):
        raise ConfigError(f"{where}: anchors and aliases are not allowed")
    try:
        raw = yaml.load(text, Loader=_Loader)  # noqa: S506 - a SafeLoader with one extra check
    except yaml.YAMLError as exc:
        raise ConfigError(f"{where}: not readable ({' '.join(str(exc).split())[:200]})") from None
    except ConfigError as exc:
        raise ConfigError(f"{where}: {exc}") from None
    except (RecursionError, ValueError, OverflowError) as exc:
        raise ConfigError(f"{where}: nested too deeply, or a number is far too long ({type(exc).__name__})") from None
    if not isinstance(raw, dict):
        raise ConfigError(f"{where}: expected names with values")
    return raw


def _tokens(text: str, where: str) -> list[Any]:
    try:
        return list(yaml.scan(text, Loader=yaml.SafeLoader))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{where}: not readable ({' '.join(str(exc).split())[:200]})") from None


def read_yaml(path: Path) -> dict[str, Any]:
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ConfigError(f"{path.name} is missing") from None
    except (OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"{path.name} cannot be read ({type(exc).__name__})") from None
    return parse_yaml(text, path.name)


def clock(text: object, where: str = "time") -> Clock:
    """ "09:15" as minutes since midnight."""
    try:
        t = time.fromisoformat(str(text)) if isinstance(text, str) and len(text) == 5 else None
    except ValueError:
        t = None
    if t is None:
        raise ConfigError(f'{where}: expected a time such as "09:15", got {text!r}')
    return Clock(t.hour * 60 + t.minute)


def show_clock(minute: int) -> str:
    return f"{minute // 60:02d}:{minute % 60:02d}"


def build[T](cls: type[T], raw: object, where: str) -> T:
    """A dataclass from the contents of a file. Every name must be known, every value of the declared type."""
    if not isinstance(raw, Mapping):
        raise ConfigError(f"{where}: expected names with values")
    fields = {f.name: f for f in dataclasses.fields(cls) if f.init}  # type: ignore[arg-type]
    unknown = [str(k) for k in raw if k not in fields]
    if unknown:
        raise ConfigError(f"{where}: unknown {', '.join(repr(u) for u in unknown)}; known are {', '.join(fields)}")
    hints = typing.get_type_hints(cls)
    values = {}
    for name, f in fields.items():
        if name in raw:
            values[name] = _convert(hints[name], raw[name], f"{where}.{name}")
        elif f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            raise ConfigError(f"{where}: {name!r} is missing")
    try:
        return cls(**values)
    except ConfigError as exc:
        raise ConfigError(f"{where}: {exc}") from None


def _convert(hint: Any, v: object, where: str) -> Any:
    if hint is Any:
        return v
    if hint is Clock:
        return clock(v, where)
    origin = typing.get_origin(hint)
    args = typing.get_args(hint)
    if origin in (typing.Union, types.UnionType):
        if v is None and type(None) in args:
            return None
        options = [a for a in args if a is not type(None)]
        problems = []
        for a in options:
            try:
                return _convert(a, v, where)
            except ConfigError as exc:
                problems.append(str(exc))
        raise ConfigError(problems[0])
    if origin is typing.Literal:
        if v in args:
            return v
        raise ConfigError(f"{where}: {v!r} is not one of {', '.join(map(str, args))}")
    if origin is tuple:
        if not isinstance(v, (list, tuple)):
            raise ConfigError(f"{where}: expected a list")
        if len(args) == 2 and args[1] is Ellipsis:
            return tuple(_convert(args[0], x, f"{where}[{i}]") for i, x in enumerate(v))
        if len(args) != len(v):
            raise ConfigError(f"{where}: expected {len(args)} values")
        return tuple(_convert(a, x, f"{where}[{i}]") for i, (a, x) in enumerate(zip(args, v, strict=True)))
    if origin in (dict, Mapping) or origin is typing.get_origin(Mapping[str, int]):
        if not isinstance(v, Mapping):
            raise ConfigError(f"{where}: expected names with values")
        return {_convert(args[0], k, where): _convert(args[1], x, f"{where}.{k}") for k, x in v.items()}
    if dataclasses.is_dataclass(hint):
        return build(hint, v, where)  # type: ignore[arg-type]
    if hint is float:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not abs(v) < 1e300:
            raise ConfigError(f"{where}: expected a number, got {str(v)[:40]!r}")
        return float(v)
    if hint is int:
        if isinstance(v, bool) or not isinstance(v, int):
            raise ConfigError(f"{where}: expected a whole number, got {v!r}")
        return v
    if hint is date:
        if type(v) is not date:
            raise ConfigError(f"{where}: expected a date such as 2026-12-31, got {v!r}")
        return v
    if hint in (str, bool):
        if type(v) is not hint:
            raise ConfigError(f"{where}: expected {'a text' if hint is str else 'true or false'}, got {v!r}")
        return v
    raise TypeError(f"{where}: no rule for the type {hint!r}")
