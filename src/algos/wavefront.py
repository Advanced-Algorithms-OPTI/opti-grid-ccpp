"""Wavefront coverage planner. The variant is fixed in docs/notes_wavefront.md.

One BFS from ``goal`` labels every reachable free cell with its step distance.
The robot then walks to the best-labelled unvisited neighbour. When it has no
unvisited neighbour (it is stuck) policy ``A`` stops and policy ``B`` walks the
shortest route to the nearest unvisited cell and carries on.
"""

import time
from dataclasses import dataclass

import numpy as np

from src.api import Cell, Path, SearchCounters
from src.algos._search import check_input, bfs_distance_field, route_to_nearest_unvisited
from src.grid.maps import DIRECTIONS

FUSE_FACTOR = 10  # a path never takes more than FUSE_FACTOR * N steps
_GOALS = ("farthest", "start")
_DIRECTIONS = ("high", "low")
_TIE_BREAKS = ("fixed", "keep_heading", "random")
_POLICIES = ("A", "B")


@dataclass(frozen=True)
class WavefrontResult:
    """Path plus the numbers profiling needs. ``plan`` returns only the path."""

    path: Path
    stuck_count: int
    nodes: int
    field_time_s: float
    escape_time_s: float
    fuse_blown: bool


def wavefront(
    grid,
    start: Cell,
    seed: int,
    *,
    goal: str = "farthest",
    direction: str = "high",
    tie_break: str = "fixed",
    policy: str = "B",
) -> WavefrontResult:
    """Run Wavefront and report the path with its search statistics.

    Defaults: ``goal="farthest"`` (free cell farthest from ``start``; ``"start"``
    uses the start cell), ``direction="high"`` (step to the unvisited neighbour with
    the highest label; a local rule, so the goal is not necessarily covered last;
    ``"low"`` walks towards the goal), ``tie_break="fixed"``
    (N, E, S, W; ``"keep_heading"`` and ``"random"`` with ``seed`` also exist),
    ``policy="B"`` (leave a dead end by BFS; ``"A"`` stops there).
    """
    _check_options(goal, direction, tie_break, policy)
    array, origin = check_input(grid, start)
    field_started = time.perf_counter()
    field, nodes = _label_field(array, origin, goal)
    field_time = time.perf_counter() - field_started
    return _walk(array, origin, field, nodes, field_time, seed, direction, tie_break, policy)


def plan(
    grid,
    start: Cell,
    seed: int,
    *,
    goal: str = "farthest",
    direction: str = "high",
    tie_break: str = "fixed",
    policy: str = "B",
    counters: SearchCounters | None = None,
) -> Path:
    """``plan(grid, start, seed)`` with the defaults of ``wavefront``.

    ``counters.nodes`` gets the BFS pop count and ``counters.backtracks`` the
    stuck count ``k`` (under both policies). ``astar_calls`` stays unset.
    """
    result = wavefront(grid, start, seed, goal=goal, direction=direction, tie_break=tie_break, policy=policy)
    if counters is not None:
        counters.nodes = result.nodes
        counters.backtracks = result.stuck_count
    return result.path


def plan_policy_a(grid, start: Cell, seed: int, counters: SearchCounters | None = None) -> Path:
    """Wavefront with policy ``A``, for runner configs that name one function."""
    return plan(grid, start, seed, policy="A", counters=counters)


def _check_options(goal: str, direction: str, tie_break: str, policy: str) -> None:
    for name, value, allowed in (
        ("goal", goal, _GOALS),
        ("direction", direction, _DIRECTIONS),
        ("tie_break", tie_break, _TIE_BREAKS),
        ("policy", policy, _POLICIES),
    ):
        if value not in allowed:
            raise ValueError(f"{name} must be one of {allowed}, got {value!r}")


def _label_field(grid: np.ndarray, start: Cell, goal: str) -> tuple[np.ndarray, int]:
    if goal == "start":
        return bfs_distance_field(grid, start)
    from_start, nodes = bfs_distance_field(grid, start)
    far = np.unravel_index(int(np.argmax(from_start)), from_start.shape)  # first max in row-major order
    field, more_nodes = bfs_distance_field(grid, (int(far[0]), int(far[1])))
    return field, nodes + more_nodes


def _walk(grid, start, field, nodes, field_time, seed, direction, tie_break, policy) -> WavefrontResult:
    free_count = int((field >= 0).sum())
    fuse = FUSE_FACTOR * free_count
    visited = np.zeros(grid.shape, dtype=bool)
    visited[start] = True
    remaining = free_count - 1
    rng = np.random.default_rng(seed) if tie_break == "random" else None
    path: Path = [start]
    heading: Cell | None = None
    stuck = 0
    escape_time = 0.0
    while remaining > 0 and len(path) - 1 < fuse:
        step = _pick_neighbor(field, visited, path[-1], direction, tie_break, heading, rng)
        if step is not None:
            heading = (step[0] - path[-1][0], step[1] - path[-1][1])
            path.append(step)
            visited[step] = True
            remaining -= 1
            continue
        stuck += 1
        if policy == "A":
            break
        escape_started = time.perf_counter()
        route, popped = route_to_nearest_unvisited(grid, path[-1], visited)
        escape_time += time.perf_counter() - escape_started
        nodes += popped
        if not route:
            break
        for cell in route[: fuse - (len(path) - 1)]:
            heading = (cell[0] - path[-1][0], cell[1] - path[-1][1])
            path.append(cell)
            if not visited[cell]:
                visited[cell] = True
                remaining -= 1
    return WavefrontResult(path, stuck, nodes, field_time, escape_time, remaining > 0 and len(path) - 1 >= fuse)


def _pick_neighbor(field, visited, cell: Cell, direction: str, tie_break: str, heading, rng) -> Cell | None:
    row, col = cell
    candidates: list[tuple[Cell, Cell]] = []  # (neighbour, step) in N, E, S, W order
    for d_row, d_col in DIRECTIONS:
        n_row, n_col = row + d_row, col + d_col
        inside = 0 <= n_row < field.shape[0] and 0 <= n_col < field.shape[1]
        if inside and field[n_row, n_col] >= 0 and not visited[n_row, n_col]:
            candidates.append(((n_row, n_col), (d_row, d_col)))
    if not candidates:
        return None
    labels = [int(field[n]) for n, _ in candidates]
    best = max(labels) if direction == "high" else min(labels)
    tied = [item for item, label in zip(candidates, labels) if label == best]
    if tie_break == "keep_heading" and heading is not None:
        for neighbor, step in tied:
            if step == heading:
                return neighbor
    if tie_break == "random":
        return tied[int(rng.integers(len(tied)))][0]
    return tied[0][0]
