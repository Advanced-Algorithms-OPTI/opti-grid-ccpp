"""Spanning Tree Coverage (STC) planner on a 2x2 coarse grid.

Owner: Ánh (T14). See SPEC.md for the shared planner contract.
"""

from collections import deque
from typing import Any

import numpy as np

from src.api import Cell, Path
from src.grid.maps import DIRECTIONS, downsample, start_in_free_coarse

VALID_TREES = frozenset({"dfs", "bfs", "prim_random", "dfs_straight"})

# Offsets relative to incoming heading for dfs_straight: straight, right, left, back.
_STRAIGHT_OFFSETS: tuple[int, ...] = (0, 1, 3, 2)


def plan(
    grid: object,
    start: Cell,
    seed: int,
    tree: str = "dfs",
    counters: Any = None,
) -> Path:
    """Plan an open 4-connected STC coverage walk starting at ``start``.

    Args:
        grid: 2-D boolean array where ``True`` marks a free cell.
        start: Starting ``(row, col)`` on a free cell.
        seed: Deterministic seed (used by ``prim_random``).
        tree: Spanning-tree builder: ``dfs``, ``bfs``, ``prim_random``, or ``dfs_straight``.
        counters: Optional ``SearchCounters`` instance populated with ``nodes``.
    """
    if tree not in VALID_TREES:
        raise ValueError(f"Unknown tree strategy {tree!r}; expected one of {sorted(VALID_TREES)}")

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

    root_coarse = (entry_cell[0] // 2, entry_cell[1] // 2)
    tree_dirs = _build_spanning_tree(coarse_free, root_coarse, tree, int(seed))
    m = len(tree_dirs)

    adj = _build_subcell_graph(tree_dirs)
    assert len(adj) == 4 * m, f"Expected {4 * m} sub-cells, got {len(adj)}"
    assert all(len(nbrs) == 2 for nbrs in adj.values()), "Every sub-cell must have degree 2"

    incoming = None if len(prefix) < 2 else (entry_cell[0] - prefix[-2][0], entry_cell[1] - prefix[-2][1])
    stc_path = _trace_open_cycle(adj, entry_cell, incoming)
    assert len(stc_path) == 4 * m, f"STC path length {len(stc_path)} != 4 * {m}"

    path = stc_path if len(prefix) == 1 else prefix[:-1] + stc_path
    if in_coarse:
        assert len(path) == 4 * m

    if counters is not None and hasattr(counters, "nodes"):
        counters.nodes = m

    return path


def _find_prefix_to_coarse(
    grid: np.ndarray,
    coarse_free: np.ndarray,
    start: Cell,
) -> list[Cell] | None:
    """BFS on fine free cells from ``start`` to the nearest cell in a free 2x2 block."""
    height, width = grid.shape
    ch, cw = coarse_free.shape
    if ch == 0 or cw == 0:
        return None

    parent: dict[Cell, Cell | None] = {start: None}
    queue: deque[Cell] = deque([start])
    target: Cell | None = None

    while queue:
        row, col = queue.popleft()
        ci, cj = row // 2, col // 2
        if ci < ch and cj < cw and coarse_free[ci, cj]:
            target = (row, col)
            break
        for dr, dc in DIRECTIONS:
            nr, nc = row + dr, col + dc
            if 0 <= nr < height and 0 <= nc < width and grid[nr, nc]:
                nxt = (nr, nc)
                if nxt not in parent:
                    parent[nxt] = (row, col)
                    queue.append(nxt)

    if target is None:
        return None

    prefix: list[Cell] = []
    curr: Cell | None = target
    while curr is not None:
        prefix.append(curr)
        curr = parent[curr]
    prefix.reverse()
    return prefix


def _build_spanning_tree(
    coarse_free: np.ndarray,
    root: Cell,
    tree: str,
    seed: int,
) -> dict[Cell, set[int]]:
    """Build a 4-connected spanning tree over reachable free coarse cells iteratively."""
    tree_dirs: dict[Cell, set[int]] = {root: set()}
    visited: set[Cell] = {root}

    def add_edge(u: Cell, v: Cell, direction: int) -> None:
        tree_dirs[u].add(direction)
        tree_dirs.setdefault(v, set()).add((direction + 2) % 4)

    if tree == "bfs":
        queue: deque[Cell] = deque([root])
        while queue:
            u = queue.popleft()
            for d, v in _free_coarse_neighbors(coarse_free, u):
                if v not in visited:
                    visited.add(v)
                    add_edge(u, v, d)
                    queue.append(v)
    elif tree in ("dfs", "dfs_straight"):
        _fill_dfs_tree(coarse_free, root, straight=(tree == "dfs_straight"), visited=visited, add_edge=add_edge)
    elif tree == "prim_random":
        _fill_prim_random_tree(coarse_free, root, seed=seed, visited=visited, add_edge=add_edge)

    return tree_dirs


def _free_coarse_neighbors(
    coarse_free: np.ndarray,
    cell: Cell,
    order: tuple[int, ...] = (0, 1, 2, 3),
) -> list[tuple[int, Cell]]:
    ch, cw = coarse_free.shape
    ui, uj = cell
    neighbors: list[tuple[int, Cell]] = []
    for d in order:
        dr, dc = DIRECTIONS[d]
        vi, vj = ui + dr, uj + dc
        if 0 <= vi < ch and 0 <= vj < cw and coarse_free[vi, vj]:
            neighbors.append((d, (vi, vj)))
    return neighbors


def _fill_dfs_tree(
    coarse_free: np.ndarray,
    root: Cell,
    straight: bool,
    visited: set[Cell],
    add_edge: Any,
) -> None:
    """Iterative DFS spanning tree; prioritizes straight heading when ``straight`` is True."""
    ch, cw = coarse_free.shape
    # Stack frame: [cell, heading_dir, next_offset_idx]
    stack: list[list[Any]] = [[root, 1, 0]]
    while stack:
        frame = stack[-1]
        u: Cell = frame[0]
        heading: int = frame[1]
        idx: int = frame[2]
        if idx >= 4:
            stack.pop()
            continue
        frame[2] = idx + 1
        d = (heading + _STRAIGHT_OFFSETS[idx]) % 4 if straight else idx
        dr, dc = DIRECTIONS[d]
        vi, vj = u[0] + dr, u[1] + dc
        if 0 <= vi < ch and 0 <= vj < cw and coarse_free[vi, vj]:
            v = (vi, vj)
            if v not in visited:
                visited.add(v)
                add_edge(u, v, d)
                stack.append([v, d, 0])


def _fill_prim_random_tree(
    coarse_free: np.ndarray,
    root: Cell,
    seed: int,
    visited: set[Cell],
    add_edge: Any,
) -> None:
    """Iterative randomized Prim's spanning tree seeded deterministically."""
    rng = np.random.default_rng(seed)
    frontier: list[tuple[Cell, Cell, int]] = [
        (root, v, d) for d, v in _free_coarse_neighbors(coarse_free, root)
    ]
    while frontier:
        pick = int(rng.integers(0, len(frontier)))
        u, v, d = frontier[pick]
        frontier[pick] = frontier[-1]
        frontier.pop()
        if v in visited:
            continue
        visited.add(v)
        add_edge(u, v, d)
        for nd, w in _free_coarse_neighbors(coarse_free, v):
            if w not in visited:
                frontier.append((v, w, nd))


def _build_subcell_graph(tree_dirs: dict[Cell, set[int]]) -> dict[Cell, list[Cell]]:
    """Construct the degree-2 sub-cell cycle graph from coarse spanning-tree edges.

    Each coarse cell (ci, cj) has 4 sub-cells in clockwise order: TL, TR, BR, BL.
    Tree borders connect sub-cells across to the adjacent coarse cell; non-tree
    borders connect the two adjacent sub-cells inside the same coarse cell.
    """
    adj: dict[Cell, list[Cell]] = {}
    for ci, cj in tree_dirs:
        r0, c0 = 2 * ci, 2 * cj
        tl = (r0, c0)
        tr = (r0, c0 + 1)
        br = (r0 + 1, c0 + 1)
        bl = (r0 + 1, c0)
        adj[tl] = []
        adj[tr] = []
        adj[br] = []
        adj[bl] = []

    for (ci, cj), dirs in tree_dirs.items():
        r0, c0 = 2 * ci, 2 * cj
        corners = (
            (r0, c0),
            (r0, c0 + 1),
            (r0 + 1, c0 + 1),
            (r0 + 1, c0),
        )
        for d, (dr, dc) in enumerate(DIRECTIONS):
            a = corners[d]
            b = corners[(d + 1) % 4]
            if d in dirs:
                adj[a].append((a[0] + dr, a[1] + dc))
                adj[b].append((b[0] + dr, b[1] + dc))
            else:
                adj[a].append(b)
                adj[b].append(a)

    return adj


def _trace_open_cycle(
    adj: dict[Cell, list[Cell]],
    entry_cell: Cell,
    incoming_step: Cell | None,
) -> Path:
    """Walk the single sub-cell cycle starting at ``entry_cell`` without closing it."""
    n0, n1 = adj[entry_cell]
    if incoming_step is not None:
        step0 = (n0[0] - entry_cell[0], n0[1] - entry_cell[1])
        step1 = (n1[0] - entry_cell[0], n1[1] - entry_cell[1])
        if step0 == incoming_step:
            next_cell = n0
        elif step1 == incoming_step:
            next_cell = n1
        else:
            next_cell = _pick_clockwise_neighbor(entry_cell, n0, n1)
    else:
        next_cell = _pick_clockwise_neighbor(entry_cell, n0, n1)

    path: Path = [entry_cell]
    curr = entry_cell
    while next_cell != entry_cell:
        path.append(next_cell)
        cand0, cand1 = adj[next_cell]
        nxt = cand1 if cand0 == curr else cand0
        curr, next_cell = next_cell, nxt
    return path


def _pick_clockwise_neighbor(entry_cell: Cell, n0: Cell, n1: Cell) -> Cell:
    """Pick the clockwise (tree-on-right) neighbor at ``entry_cell``."""
    sub_pos = (entry_cell[0] % 2, entry_cell[1] % 2)
    # In _build_subcell_graph, corners[0] (TL) gets its CW edge at index 0;
    # TR, BR, BL get their CCW edge at index 0 and CW edge at index 1.
    return n0 if sub_pos == (0, 0) else n1
