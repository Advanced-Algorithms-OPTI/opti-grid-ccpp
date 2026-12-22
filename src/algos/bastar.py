"""Four-connected boustrophedon coverage with A* backtracking."""

from dataclasses import dataclass
from math import hypot
from time import perf_counter_ns

import numpy as np

from src.algos.astar import astar

Cell = tuple[int, int]
Path = list[Cell]

_DIRECTIONS: tuple[Cell, ...] = ((-1, 0), (0, 1), (1, 0), (0, -1))


@dataclass(frozen=True)
class BastarStats:
    """Counters needed by the runner for one BA* plan."""

    backtracks: int
    astar_calls: int
    astar_expanded: int
    boustrophedon_seconds: float
    astar_seconds: float
    frontier_update_seconds: float


def plan(grid: np.ndarray, start: Cell, seed: int) -> Path:
    """Return a deterministic BA* coverage path starting at ``start``."""
    path, _ = _run(grid, start, seed, profile=False)
    return path


def plan_with_stats(grid: np.ndarray, start: Cell, seed: int) -> tuple[Path, BastarStats]:
    """Return a BA* path and its backtracking/A* counters.

    ``seed`` is accepted for the common planner interface; BA* itself is
    deterministic and does not use randomness. Phase timing is enabled here,
    but not in :func:`plan`, so ordinary runtime measurements avoid profiling
    clock overhead.
    """
    return _run(grid, start, seed, profile=True)


def _run(
    grid: np.ndarray, start: Cell, seed: int, *, profile: bool
) -> tuple[Path, BastarStats]:
    """Shared planner implementation; only instrumented calls read the clock."""
    del seed
    array = np.asarray(grid, dtype=bool)
    if array.ndim != 2:
        raise ValueError("grid must be a 2-D array")
    origin = _cell(start)
    if not _free(array, origin):
        raise ValueError("start must be an in-bounds free cell")

    visited: set[Cell] = {origin}
    path: Path = [origin]
    frontier: set[Cell] = set()
    frontier_order: list[Cell] = []
    current = origin
    direction = (0, 1)
    backtracks = 0
    astar_calls = 0
    astar_expanded = 0
    boustrophedon_ns = 0
    astar_ns = 0
    frontier_update_ns = 0

    def refresh(cell: Cell) -> None:
        nonlocal frontier_update_ns
        before = perf_counter_ns() if profile else 0
        _refresh_around(array, visited, cell, frontier, frontier_order)
        if profile:
            frontier_update_ns += perf_counter_ns() - before

    def remove_frontier(cell: Cell) -> None:
        nonlocal frontier_update_ns
        before = perf_counter_ns() if profile else 0
        _remove_frontier(cell, frontier)
        if profile:
            frontier_update_ns += perf_counter_ns() - before

    before = perf_counter_ns() if profile else 0
    _refresh_frontier(array, visited, current, frontier, frontier_order)
    if profile:
        frontier_update_ns += perf_counter_ns() - before
    while True:
        before = perf_counter_ns() if profile else 0
        step = _sweep_step(array, visited, current, direction)
        if step is not None:
            next_cell, direction = step
            path.append(next_cell)
            visited.add(next_cell)
            current = next_cell
            if profile:
                boustrophedon_ns += perf_counter_ns() - before
            refresh(current)
            continue
        if profile:
            boustrophedon_ns += perf_counter_ns() - before

        # No unvisited 4-neighbor exists: this is a genuine critical point.
        remove_frontier(current)
        target = _choose_frontier(current, frontier, frontier_order)
        if target is None:
            break

        astar_calls += 1
        visited_grid = np.zeros(array.shape, dtype=bool)
        for row, col in visited:
            visited_grid[row, col] = True
        before = perf_counter_ns() if profile else 0
        backtrack_path, expanded = astar(visited_grid, current, target)
        if profile:
            astar_ns += perf_counter_ns() - before
        astar_expanded += expanded
        if backtrack_path is None:
            # A visited frontier must normally be reachable from current; a
            # stale/unreachable entry is discarded rather than looping.
            remove_frontier(target)
            continue

        path.extend(backtrack_path[1:])
        current = target
        backtracks += 1
        direction = _direction_after_path(backtrack_path, direction)
        refresh(current)

    return path, BastarStats(
        backtracks=backtracks,
        astar_calls=astar_calls,
        astar_expanded=astar_expanded,
        boustrophedon_seconds=boustrophedon_ns / 1e9,
        astar_seconds=astar_ns / 1e9,
        frontier_update_seconds=frontier_update_ns / 1e9,
    )


def _sweep_step(
    grid: np.ndarray, visited: set[Cell], current: Cell, direction: Cell
) -> tuple[Cell, Cell] | None:
    candidates = [direction, _left(direction), _right(direction), _reverse(direction)]
    for index, delta in enumerate(candidates):
        candidate = current[0] + delta[0], current[1] + delta[1]
        if _free(grid, candidate) and candidate not in visited:
            # A lateral/behind move starts the next run in the opposite
            # direction, preserving the boustrophedon alternation.
            next_direction = direction if index == 0 else _reverse(direction)
            return candidate, next_direction
    return None


def _choose_frontier(current: Cell, frontier: set[Cell], order: list[Cell]) -> Cell | None:
    choices = [cell for cell in order if cell in frontier]
    if not choices:
        return None
    return min(choices, key=lambda cell: hypot(cell[0] - current[0], cell[1] - current[1]))


def _refresh_around(
    grid: np.ndarray,
    visited: set[Cell],
    cell: Cell,
    frontier: set[Cell],
    order: list[Cell],
) -> None:
    affected = [cell]
    affected.extend(_neighbors(grid, cell))
    for candidate in affected:
        _refresh_frontier(grid, visited, candidate, frontier, order)


def _refresh_frontier(
    grid: np.ndarray,
    visited: set[Cell],
    cell: Cell,
    frontier: set[Cell],
    order: list[Cell],
) -> None:
    if cell not in visited:
        return
    has_unvisited = any(neighbor not in visited for neighbor in _neighbors(grid, cell))
    if has_unvisited and cell not in frontier:
        frontier.add(cell)
        order.append(cell)
    elif not has_unvisited:
        frontier.discard(cell)


def _remove_frontier(cell: Cell, frontier: set[Cell]) -> None:
    frontier.discard(cell)


def _neighbors(grid: np.ndarray, cell: Cell):
    for delta in _DIRECTIONS:
        candidate = cell[0] + delta[0], cell[1] + delta[1]
        if _free(grid, candidate):
            yield candidate


def _direction_after_path(path: Path, fallback: Cell) -> Cell:
    if len(path) < 2:
        return fallback
    last, current = path[-2], path[-1]
    return current[0] - last[0], current[1] - last[1]


def _left(direction: Cell) -> Cell:
    return -direction[1], direction[0]


def _right(direction: Cell) -> Cell:
    return direction[1], -direction[0]


def _reverse(direction: Cell) -> Cell:
    return -direction[0], -direction[1]


def _cell(cell: Cell) -> Cell:
    return int(cell[0]), int(cell[1])


def _free(grid: np.ndarray, cell: Cell) -> bool:
    row, col = cell
    return 0 <= row < grid.shape[0] and 0 <= col < grid.shape[1] and bool(grid[row, col])
