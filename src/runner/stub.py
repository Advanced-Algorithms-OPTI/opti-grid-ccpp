"""Stand-in planner used until STC, Wavefront, and BA* are wired in.

``plan`` walks one free 4-neighbor, or stays on ``start`` when that step does
not exist. It does not fill search counters. ``plan_counted``, ``plan_fail``,
and ``plan_block`` exist so the runner tests can force counts, an exception,
and a timeout.
"""

import time

from src.grid.maps import DIRECTIONS


def plan(grid, start, seed):
    """One 4-connected step, or ``[start]`` when no free neighbor exists."""
    row, col = int(start[0]), int(start[1])
    shift = int(seed) % len(DIRECTIONS)
    order = DIRECTIONS[shift:] + DIRECTIONS[:shift]
    height, width = grid.shape
    for d_row, d_col in order:
        next_row = row + d_row
        next_col = col + d_col
        if 0 <= next_row < height and 0 <= next_col < width and bool(grid[next_row, next_col]):
            return [(row, col), (next_row, next_col)]
    return [(row, col)]


def plan_counted(grid, start, seed, counters=None):
    """Same walk as ``plan``, with fixed counters for the CSV columns."""
    if counters is not None:
        counters.nodes = 4
        counters.backtracks = 1
        counters.astar_calls = 2
    return plan(grid, start, seed)


def plan_fail(grid, start, seed):
    """Raise, so the runner can record an error row and keep going."""
    del grid, start, seed
    raise RuntimeError("planner failed")


def plan_block(grid, start, seed):
    """Sleep past any short timeout. The parent process stops this run."""
    del grid, start, seed
    time.sleep(30)
    return [(0, 0)]
