"""Errors this program raises on purpose. Anything else is a mistake in the program."""

from __future__ import annotations


class TruthError(Exception):
    """Base class."""


class ConfigError(TruthError):
    """A settings file is missing something, has something unknown, or has a value that makes no sense."""


class DataError(TruthError):
    """Prices are missing, damaged or not what they claim to be."""


class HoldoutLocked(TruthError):
    """Days that nobody may look at yet were asked for."""


class RegistryBroken(TruthError):
    """The record of experiments was changed or lost."""


class RuleError(TruthError):
    """A strategy file asks for something the strategy language does not allow."""


class InvalidRun(TruthError):
    """An experiment cannot be judged, because an input is missing or not finite. This is never a verdict."""
