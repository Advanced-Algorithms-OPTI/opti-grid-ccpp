"""BFS helpers shared by the Wavefront and baseline planners."""

from collections import deque

import numpy as np

from src.api import Cell
from src.grid.maps import DIRECTIONS


def check_input(grid, start: Cell) -> tuple[np.ndarray, Cell]:
    """Return ``grid`` as a bool array and ``start`` as ints; raise if start is not free."""
    array = np.asarray(grid, dtype=bool)
    if array.ndim != 2:
        raise ValueError("grid must be 2-D")
    origin = (int(start[0]), int(start[1]))
    inside = 0 <= origin[0] < array.shape[0] and 0 <= origin[1] < array.shape[1]
    if not inside or not array[origin]:
        raise ValueError(f"start {origin} is not a free cell")
    return array, origin


def bfs_distance_field(grid: np.ndarray, source: Cell) -> tuple[np.ndarray, int]:
    """Steps from ``source`` to every reachable free cell, as an ``int32`` field.

    Cells that are blocked or unreachable stay at -1. Also returns how many
    cells were taken off the queue, for the ``nodes`` counter.
    """
    height, width = grid.shape
    field = np.full(grid.shape, -1, dtype=np.int32)
    field[source] = 0
    queue: deque[Cell] = deque([source])
    popped = 0
    while queue:
        row, col = queue.popleft()
        popped += 1
        next_label = field[row, col] + 1
        for d_row, d_col in DIRECTIONS:
            n_row, n_col = row + d_row, col + d_col
            if 0 <= n_row < height and 0 <= n_col < width and grid[n_row, n_col] and field[n_row, n_col] < 0:
                field[n_row, n_col] = next_label
                queue.append((n_row, n_col))
    return field, popped


def route_to_nearest_unvisited(grid: np.ndarray, origin: Cell, visited: np.ndarray) -> tuple[list[Cell], int]:
    """Shortest free-cell route from ``origin`` to the nearest unvisited cell.

    The route excludes ``origin`` and ends on the unvisited cell. It is empty
    when no unvisited cell can be reached. Ties follow the N, E, S, W order, so
    the result is deterministic. Also returns the number of cells popped.
    """
    height, width = grid.shape
    parent: dict[Cell, Cell | None] = {origin: None}
    queue: deque[Cell] = deque([origin])
    popped = 0
    while queue:
        cell = queue.popleft()
        popped += 1
        row, col = cell
        for d_row, d_col in DIRECTIONS:
            n_row, n_col = row + d_row, col + d_col
            if not (0 <= n_row < height and 0 <= n_col < width) or not grid[n_row, n_col]:
                continue
            neighbor = (n_row, n_col)
            if neighbor in parent:
                continue
            parent[neighbor] = cell
            if not visited[n_row, n_col]:
                return _unwind(parent, neighbor), popped
            queue.append(neighbor)
    return [], popped


def _unwind(parent: dict[Cell, Cell | None], goal: Cell) -> list[Cell]:
    route: list[Cell] = []
    cell: Cell | None = goal
    while parent[cell] is not None:
        route.append(cell)
        cell = parent[cell]
    route.reverse()
    return route
