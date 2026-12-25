"""Turn-minimizing Spanning Tree Coverage (T45 extension).

Starts from an E4a STC spanning tree (default baseline: ``dfs_straight``, the
lowest-turn strategy from E4a) and runs local search over single edge-swap
neighbors: remove one tree edge and add one non-tree edge reconnecting the two
components. Each candidate evaluation rebuilds the sub-cell cycle graph and
traces the sub-cell cycle from scratch, optimizing total turns on the closed
sub-cell cycle (excluding any approach prefix) rather than path length. ``plan``
still returns the open 4-connected path starting at ``start`` per SPEC §6-7.

Owner: Ánh (T45). Does not modify ``src/algos/stc.py``.
"""

from __future__ import annotations

from collections import deque
import math
from typing import Any

import numpy as np

from src.algos.stc import (
    VALID_TREES,
    _build_spanning_tree,
    _build_subcell_graph,
    _find_prefix_to_coarse,
    _trace_open_cycle,
)
from src.api import Cell, Path
from src.grid.maps import DIRECTIONS, downsample, start_in_free_coarse

VALID_METHODS: frozenset[str] = frozenset({"hill_climbing", "simulated_annealing"})
DEFAULT_BASELINE_TREE: str = "dfs_straight"
DEFAULT_METHOD: str = "hill_climbing"
DEFAULT_BUDGET: int = 200

_Edge = tuple[Cell, Cell, int]


def plan(
    grid: object,
    start: Cell,
    seed: int,
    *,
    baseline_tree: str = DEFAULT_BASELINE_TREE,
    method: str = DEFAULT_METHOD,
    budget: int = DEFAULT_BUDGET,
    counters: Any = None,
) -> Path:
    """Plan a 4-connected STC walk with local-search turn reduction on the spanning tree.

    Args:
        grid: 2-D boolean array where ``True`` marks a free cell.
        start: Starting ``(row, col)`` on a free cell.
        seed: Deterministic seed for baseline tree (if ``prim_random``) and local search.
        baseline_tree: Initial STC tree strategy from E4a (default: ``dfs_straight``).
        method: Local-search algorithm: ``hill_climbing`` or ``simulated_annealing``.
        budget: Maximum number of neighbor evaluations (each rebuilds the sub-cell cycle).
        counters: Optional ``SearchCounters`` instance populated with ``nodes``.
    """
    if baseline_tree not in VALID_TREES:
        raise ValueError(
            f"Unknown baseline_tree {baseline_tree!r}; expected one of {sorted(VALID_TREES)}"
        )
    if method not in VALID_METHODS:
        raise ValueError(f"Unknown method {method!r}; expected one of {sorted(VALID_METHODS)}")
    if isinstance(budget, bool) or not isinstance(budget, int) or budget < 0:
        raise ValueError(f"budget must be a non-negative int, got {budget!r}")

    array = np.asarray(grid, dtype=bool)
    if array.ndim != 2:
        raise ValueError("grid must be 2-D")

    origin = (int(start[0]), int(start[1]))
    height, width = array.shape
    if not (0 <= origin[0] < height and 0 <= origin[1] < width):
        raise ValueError(f"start {origin} is out of bounds for grid shape {array.shape}")
    if not bool(array[origin]):
        raise ValueError(f"start {origin} is on an obstacle")

    coarse_free = downsample(array, 2)
    in_coarse = start_in_free_coarse(array, origin)

    if in_coarse:
        prefix: list[Cell] = [origin]
        entry_cell = origin
    else:
        found = _find_prefix_to_coarse(array, coarse_free, origin)
        if found is None:
            if counters is not None and hasattr(counters, "nodes"):
                counters.nodes = 1
            return [origin]
        prefix = found
        entry_cell = prefix[-1]

    incoming = (
        None
        if len(prefix) < 2
        else (entry_cell[0] - prefix[-2][0], entry_cell[1] - prefix[-2][1])
    )
    root_coarse = (entry_cell[0] // 2, entry_cell[1] // 2)
    tree_dirs = _build_spanning_tree(coarse_free, root_coarse, baseline_tree, int(seed))
    m = len(tree_dirs)

    best_path = _rebuild_path(tree_dirs, prefix, entry_cell, incoming, m)
    if m <= 1 or budget == 0:
        if counters is not None and hasattr(counters, "nodes"):
            counters.nodes = m
        return best_path

    non_tree_edges = _collect_non_tree_edges(tree_dirs)
    if not non_tree_edges:
        if counters is not None and hasattr(counters, "nodes"):
            counters.nodes = m
        return best_path

    rng = np.random.default_rng(int(seed))

    def cycle_turns(path: Path) -> int:
        cycle = path[len(prefix) - 1 :]
        return _count_turns(cycle + cycle[:2])

    curr_turns = cycle_turns(best_path)
    best_turns = curr_turns

    t0 = 2.0
    t_min = 0.05

    for step in range(budget):
        add_idx = int(rng.integers(0, len(non_tree_edges)))
        e_add = non_tree_edges[add_idx]
        cycle_edges = _tree_path_edges(tree_dirs, e_add[0], e_add[1])
        # Prefer removing a cycle edge incident to e_add's endpoints (local corner swap)
        # while keeping uniform sampling over the whole cycle for full reachability.
        if len(cycle_edges) > 2 and float(rng.random()) < 0.8:
            e_rem = cycle_edges[0] if int(rng.integers(0, 2)) == 0 else cycle_edges[-1]
        else:
            e_rem = cycle_edges[int(rng.integers(0, len(cycle_edges)))]

        # Apply edge swap: remove e_rem, add e_add (reconnects the two components).
        _remove_edge(tree_dirs, e_rem)
        _add_edge(tree_dirs, e_add)

        # Always rebuild the sub-cell graph and trace the open cycle from scratch.
        cand_path = _rebuild_path(tree_dirs, prefix, entry_cell, incoming, m)
        cand_turns = cycle_turns(cand_path)

        accept = False
        if method == "hill_climbing":
            accept = cand_turns <= curr_turns
        else:
            delta = cand_turns - curr_turns
            if delta <= 0:
                accept = True
            else:
                frac = step / max(1, budget - 1) if budget > 1 else 1.0
                temp = t0 * ((t_min / t0) ** frac)
                accept = float(rng.random()) < math.exp(-delta / temp)

        if accept:
            curr_turns = cand_turns
            non_tree_edges[add_idx] = _canonical_edge(e_rem)
            if cand_turns < best_turns:
                best_turns = cand_turns
                best_path = cand_path
        else:
            # Revert edge swap.
            _remove_edge(tree_dirs, e_add)
            _add_edge(tree_dirs, e_rem)

    if counters is not None and hasattr(counters, "nodes"):
        counters.nodes = m
    return best_path


def _rebuild_path(
    tree_dirs: dict[Cell, set[int]],
    prefix: list[Cell],
    entry_cell: Cell,
    incoming: Cell | None,
    m: int,
) -> Path:
    """Rebuild the degree-2 sub-cell graph and trace the open STC path from scratch."""
    adj = _build_subcell_graph(tree_dirs)
    assert len(adj) == 4 * m, f"Expected {4 * m} sub-cells, got {len(adj)}"
    stc_path = _trace_open_cycle(adj, entry_cell, incoming)
    assert len(stc_path) == 4 * m, f"STC path length {len(stc_path)} != 4 * {m}"
    return stc_path if len(prefix) == 1 else prefix[:-1] + stc_path


def _count_turns(path: Path) -> int:
    """Count total 90-degree and 180-degree turns along a 4-connected path."""
    if len(path) < 3:
        return 0
    turns = 0
    prev_r, prev_c = path[0]
    curr_r, curr_c = path[1]
    dr0 = curr_r - prev_r
    dc0 = curr_c - prev_c
    for idx in range(2, len(path)):
        nxt_r, nxt_c = path[idx]
        dr1 = nxt_r - curr_r
        dc1 = nxt_c - curr_c
        if dr0 != dr1 or dc0 != dc1:
            turns += 1
        curr_r, curr_c = nxt_r, nxt_c
        dr0, dc0 = dr1, dc1
    return turns


def _canonical_edge(edge: _Edge) -> _Edge:
    u, v, d = edge
    if u < v:
        return (u, v, d)
    return (v, u, (d + 2) % 4)


def _collect_non_tree_edges(tree_dirs: dict[Cell, set[int]]) -> list[_Edge]:
    """Return all canonical coarse-grid edges between vertices in ``tree_dirs`` not in the tree."""
    non_tree: list[_Edge] = []
    for u, dirs in tree_dirs.items():
        ui, uj = u
        # Only inspect East (1) and South (2) so each undirected edge is visited once with u < v.
        for d in (1, 2):
            if d in dirs:
                continue
            dr, dc = DIRECTIONS[d]
            v = (ui + dr, uj + dc)
            if v in tree_dirs:
                non_tree.append((u, v, d))
    non_tree.sort()
    return non_tree


def _tree_path_edges(tree_dirs: dict[Cell, set[int]], start: Cell, goal: Cell) -> list[_Edge]:
    """Return the unique sequence of tree edges connecting ``start`` to ``goal``."""
    parent: dict[Cell, tuple[Cell, int] | None] = {start: None}
    queue: deque[Cell] = deque([start])
    while queue:
        u = queue.popleft()
        if u == goal:
            break
        ui, uj = u
        for d in tree_dirs[u]:
            dr, dc = DIRECTIONS[d]
            v = (ui + dr, uj + dc)
            if v not in parent:
                parent[v] = (u, d)
                queue.append(v)

    edges: list[_Edge] = []
    curr = goal
    while curr != start:
        prev_info = parent[curr]
        assert prev_info is not None, f"Disconnected spanning tree between {start} and {goal}"
        u, d = prev_info
        edges.append((u, curr, d))
        curr = u
    return edges


def _add_edge(tree_dirs: dict[Cell, set[int]], edge: _Edge) -> None:
    u, v, d = edge
    tree_dirs[u].add(d)
    tree_dirs[v].add((d + 2) % 4)


def _remove_edge(tree_dirs: dict[Cell, set[int]], edge: _Edge) -> None:
    u, v, d = edge
    tree_dirs[u].remove(d)
    tree_dirs[v].remove((d + 2) % 4)
