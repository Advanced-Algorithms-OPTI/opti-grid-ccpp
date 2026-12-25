"""Two simple reference planners: boustrophedon and greedy nearest-unvisited."""

import numpy as np

from src.api import Cell, Path, SearchCounters
from src.algos._search import check_input, route_to_nearest_unvisited
from src.grid.maps import DIRECTIONS, component_mask

FUSE_FACTOR = 10  # greedy_nearest stops after FUSE_FACTOR * N steps


def boustrophedon(grid, start: Cell, seed: int) -> Path:
    """Zig-zag sweep with no backtracking. Deterministic: ``seed`` is not used.

    The robot first heads east. It keeps going while the next cell is free and
    new. Otherwise it steps one row down and reverses; if that cell is blocked
    or already visited it stops. Cells left behind or above ``start`` are
    skipped, so coverage can be below 100%.
    """
    array, origin = check_input(grid, start)
    height, width = array.shape
    visited = np.zeros(array.shape, dtype=bool)
    visited[origin] = True
    path: Path = [origin]
    row, col = origin
    sweep = 1
    while True:
        ahead = (row, col + sweep)
        below = (row + 1, col)
        if _is_new_free(array, visited, ahead, height, width):
            row, col = ahead
        elif _is_new_free(array, visited, below, height, width):
            row, col = below
            sweep = -sweep
        else:
            return path
        visited[row, col] = True
        path.append((row, col))


def greedy_nearest(grid, start: Cell, seed: int, counters: SearchCounters | None = None) -> Path:
    """Walk to an unvisited neighbour (N, E, S, W); else BFS to the nearest unvisited cell.

    No randomness, so ``seed`` is not used. Stops when the component of
    ``start`` is covered or after ``10 * N`` steps. ``counters.nodes`` gets
    the BFS pop count and ``counters.backtracks`` the number of BFS jumps.
    """
    array, origin = check_input(grid, start)
    height, width = array.shape
    free_count = int(component_mask(array, origin).sum())
    fuse = FUSE_FACTOR * free_count
    visited = np.zeros(array.shape, dtype=bool)
    visited[origin] = True
    remaining = free_count - 1
    path: Path = [origin]
    nodes = 0
    jumps = 0
    while remaining > 0 and len(path) - 1 < fuse:
        step = _first_new_neighbor(array, visited, path[-1], height, width)
        route = [step] if step is not None else None
        if route is None:
            route, popped = route_to_nearest_unvisited(array, path[-1], visited)
            nodes += popped
            jumps += 1
            if not route:
                break
        for cell in route[: fuse - (len(path) - 1)]:
            path.append(cell)
            if not visited[cell]:
                visited[cell] = True
                remaining -= 1
    if counters is not None:
        counters.nodes = nodes
        counters.backtracks = jumps
    return path


def _is_new_free(grid, visited, cell: Cell, height: int, width: int) -> bool:
    row, col = cell
    return 0 <= row < height and 0 <= col < width and bool(grid[row, col]) and not visited[row, col]


def _first_new_neighbor(grid, visited, cell: Cell, height: int, width: int) -> Cell | None:
    for d_row, d_col in DIRECTIONS:
        neighbor = (cell[0] + d_row, cell[1] + d_col)
        if _is_new_free(grid, visited, neighbor, height, width):
            return neighbor
    return None
