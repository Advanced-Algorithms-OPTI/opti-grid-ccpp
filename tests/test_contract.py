from pathlib import Path

from src.api import Cell, Planner

ROOT = Path(__file__).resolve().parents[1]


def test_planner_protocol_accepts_the_signature():
    def plan(grid: object, start: Cell, seed: int) -> list[Cell]:
        del grid, seed
        return [start]

    planner: Planner = plan
    assert planner(None, (1, 2), 0) == [(1, 2)]


def test_spec_locks_the_required_decisions():
    text = (ROOT / "SPEC.md").read_text(encoding="utf-8")
    for needle in (
        "plan(grid, start, seed)",
        "4 hướng",
        "2×2",
        "coverage",
        "length",
        "turns90",
        "turns180",
        "overlap",
    ):
        assert needle in text
