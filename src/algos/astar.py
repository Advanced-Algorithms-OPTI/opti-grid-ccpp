"""A* shortest-path search on a four-connected boolean grid."""

from heapq import heappop, heappush
from itertools import count
from typing import Optional

import numpy as np

Cell = tuple[int, int]
Path = list[Cell]
SearchResult = tuple[Optional[Path], int]

_DIRECTIONS: tuple[Cell, ...] = ((-1, 0), (0, 1), (1, 0), (0, -1))


def astar(
    grid: np.ndarray, start: Cell, goal: Cell, heuristic: str = "manhattan"
) -> SearchResult:
    """Return ``(path, expanded)`` for the shortest path from ``start`` to ``goal``.

    ``path`` includes both endpoints, or is ``None`` when the goal cannot be
    reached. ``expanded`` counts non-stale nodes popped from the heap,
    including the goal when it is reached. Blocked cells are never pushed.
    """
    if heuristic not in {"manhattan", "zero"}:
        raise ValueError("heuristic must be 'manhattan' or 'zero'")
    array = np.asarray(grid, dtype=bool)
    _validate_grid(array)
    origin = _as_cell(start)
    target = _as_cell(goal)
    if not _is_free(array, origin) or not _is_free(array, target):
        return None, 0
    if origin == target:
        return [origin], 1

    order = count()
    distances: dict[Cell, int] = {origin: 0}
    previous: dict[Cell, Cell] = {}
    heap: list[tuple[int, int, int, Cell]] = [
        (_heuristic(origin, target, heuristic), 0, next(order), origin)
    ]
    expanded = 0

    while heap:
        _, distance, _, cell = heappop(heap)
        if distance != distances.get(cell):
            continue
        expanded += 1
        if cell == target:
            return _reconstruct(previous, target), expanded

        for neighbor in _neighbors(array, cell):
            new_distance = distance + 1
            if new_distance >= distances.get(neighbor, float("inf")):
                continue
            distances[neighbor] = new_distance
            previous[neighbor] = cell
            priority = new_distance + _heuristic(neighbor, target, heuristic)
            heappush(heap, (priority, new_distance, next(order), neighbor))

    return None, expanded


def _neighbors(grid: np.ndarray, cell: Cell):
    row, col = cell
    height, width = grid.shape
    for d_row, d_col in _DIRECTIONS:
        next_row, next_col = row + d_row, col + d_col
        if 0 <= next_row < height and 0 <= next_col < width and grid[next_row, next_col]:
            yield next_row, next_col


def _reconstruct(previous: dict[Cell, Cell], goal: Cell) -> Path:
    path = [goal]
    while path[-1] in previous:
        path.append(previous[path[-1]])
    path.reverse()
    return path


def _manhattan(left: Cell, right: Cell) -> int:
    return abs(left[0] - right[0]) + abs(left[1] - right[1])


def _heuristic(left: Cell, right: Cell, name: str) -> int:
    return _manhattan(left, right) if name == "manhattan" else 0


def _is_free(grid: np.ndarray, cell: Cell) -> bool:
    row, col = cell
    return 0 <= row < grid.shape[0] and 0 <= col < grid.shape[1] and bool(grid[row, col])


def _as_cell(cell: Cell) -> Cell:
    row, col = cell
    return int(row), int(col)


def _validate_grid(grid: np.ndarray) -> None:
    if grid.ndim != 2:
        raise ValueError("grid must be a 2-D array")
