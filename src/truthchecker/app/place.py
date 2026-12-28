"""Where everything lies. One folder that can be moved as a whole; only the second copy of the records is kept outside it."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

from truthchecker.core.errors import ConfigError
from truthchecker.core.settings import build, read_yaml
from truthchecker.records.files import write_whole
from truthchecker.trading.charges import UNKNOWN

MOST_FOLLOWED = 12


@dataclass(frozen=True)
class Place:
    root: Path
    practice: bool = False  # invented prices, in a folder of its own
    replay: bool = False  # a practice day with the real prices of a day that is over

    def __post_init__(self) -> None:
        if self.replay and not self.practice:
            raise ConfigError("a replay is a kind of practice day")

    @property
    def _base(self) -> Path:
        return self.root / ("replay" if self.replay else "practice") if self.practice else self.root

    @property
    def config(self) -> Path:
        return self.root / "config"

    @property
    def own(self) -> Path:
        return self.root / "my_strategies"

    @property
    def prices(self) -> Path:
        return (self.root if self.replay else self._base) / "data" / "prices"  # real prices are the same everywhere

    @property
    def datasets(self) -> Path:
        return self._base / "data" / "datasets"

    @property
    def records(self) -> Path:
        return self._base / "records"

    @property
    def results(self) -> Path:
        return self._base / "results"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def second(self) -> Path:
        """Folder of the second copies, the same for every program folder of this user. So another folder is no fresh start. Practice
        days have none; their folder can be deleted at any time."""
        home = os.environ.get("TRUTHCHECKER_COPIES")  # the tests use this
        if home is None:
            local = os.environ.get("LOCALAPPDATA") if sys.platform == "win32" else None
            home = str(Path(local) if local else Path.home() / ".local" / "share")
        return Path(home) / "TruthChecker"


@dataclass(frozen=True)
class Choices:
    """config/my_settings.yaml: what the owner decides."""

    broker: str = UNKNOWN
    follow: tuple[str, ...] = ()
    port: int = 8765

    def __post_init__(self) -> None:
        if len(self.follow) > MOST_FOLLOWED or len(set(self.follow)) != len(self.follow):
            raise ConfigError(f"at most {MOST_FOLLOWED} different strategies can be followed")
        if not 1024 <= self.port <= 65000:
            raise ConfigError("the port must be between 1024 and 65000")


FILE = "my_settings.yaml"
_TEXT = """# Your choices. The page "Settings" writes this file; you can also change it here while the program is closed.
#
# broker   UNKNOWN, or one of the names in brokerage.yaml. While it is UNKNOWN the cheapest plan is used and no strategy can earn
#          the best verdict.
# follow   strategies that are followed on real prices with pretend money
# port     the number in the address of the pages, only to be changed if another program uses it
broker: {broker}
follow: {follow}
port: {port}
"""


def load_choices(config: Path) -> Choices:
    path = config / FILE
    return build(Choices, read_yaml(path), FILE) if path.exists() else Choices()


def save_choices(config: Path, c: Choices) -> None:
    text = _TEXT.format(broker=json.dumps(c.broker), follow=json.dumps(list(c.follow)), port=c.port)
    write_whole(config / FILE, text.encode())


__all__ = ["FILE", "MOST_FOLLOWED", "Choices", "Place", "load_choices", "save_choices"]
