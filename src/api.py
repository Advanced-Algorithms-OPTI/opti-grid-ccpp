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
