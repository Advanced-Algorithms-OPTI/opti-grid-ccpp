"""Interface contract for every planner. The prose definition is SPEC.md.

Algorithms implement ``plan``. They do not compute official metrics.
"""

from typing import Protocol

Cell = tuple[int, int]
Path = list[Cell]


class Planner(Protocol):
    def __call__(self, grid: object, start: Cell, seed: int) -> Path:
        """Return a 4-connected walk on free cells. ``path[0]`` is ``start``.

        ``grid`` is a 2-D ``numpy.ndarray`` of bool, ``True`` = free.
        ``start`` is ``(row, column)``. ``seed`` makes the result deterministic.
        """


class SearchCounters:
    """Counts a planner may fill in. The runner logs only fields that are set.

    ``plan`` stays ``plan(grid, start, seed)``. A planner that measures these
    counts also accepts ``counters`` and assigns the fields it actually has.
    Leave the others as ``None`` so the CSV stays blank instead of zero.
    """

    def __init__(self) -> None:
        self.nodes: int | None = None
        self.backtracks: int | None = None
        self.astar_calls: int | None = None
