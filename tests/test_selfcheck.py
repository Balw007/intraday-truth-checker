"""Every case of the self-check comes out as announced. They take a few minutes together, so they are marked slow."""

from __future__ import annotations

from pathlib import Path

import pytest

from truthchecker.research.selfcheck import CASES, Case, Lab


@pytest.fixture(scope="module")
def lab(config: Path, tmp_path_factory: pytest.TempPathFactory) -> Lab:
    return Lab(config, tmp_path_factory.mktemp("lab"))


@pytest.mark.slow
@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_the_program_says_what_is_true(lab: Lab, case: Case):
    found = case.run(lab)
    assert found.passed, f"expected: {case.expected}; found: {found.text}"


def test_every_case_is_there_once():
    assert len(CASES) == 22 and len({c.id for c in CASES}) == 22 and all(c.expected and c.title for c in CASES)
