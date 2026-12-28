from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from truthchecker.core.sessions import Calendar, load_calendar
from truthchecker.data.markets import invent
from truthchecker.data.tables import Tables

CONFIG = Path(__file__).resolve().parents[1] / "config"


@pytest.fixture(scope="session")
def config() -> Path:
    return CONFIG


@pytest.fixture(scope="session")
def calendar() -> Calendar:
    return load_calendar(CONFIG / "calendar.yaml")


@pytest.fixture(scope="session")
def small(calendar: Calendar) -> Tables:
    """Six invented stocks over the first 60 sessions."""
    return invent(tuple(calendar.full_days(date(2022, 1, 3), date(2022, 3, 31))[:60]), stocks=6, seed=5)
