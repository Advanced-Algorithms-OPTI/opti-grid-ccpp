from types import SimpleNamespace

import numpy as np
import pytest

from src.algos.stc import plan
from src.api import Planner
from src.eval import evaluate
from src.grid import component_mask, downsample, random_obstacles, sample_start, start_in_free_coarse
from src.grid.maps import DIRECTIONS


def test_stc_matches_planner_protocol():
    planner: Planner = plan
    grid = np.ones((4, 4), dtype=bool)
    path = planner(grid, (0, 0), 0)
    assert path[0] == (0, 0)


@pytest.mark.parametrize("tree", ["dfs", "bfs", "prim_random", "dfs_straight"])
def test_stc_empty_even_grid_full_coverage_zero_overlap(tree: str):
    grid = np.ones((8, 8), dtype=bool)
    start = (0, 0)
    path = plan(grid, start, seed=42, tree=tree)
    metrics = evaluate(grid, start, path)

    assert metrics["valid"] is True
    assert metrics["coverage"] == 1.0
    assert metrics["overlap"] == 0.0
    assert len(path) == 64
    assert metrics["length"] == 63


@pytest.mark.parametrize("tree", ["dfs", "bfs", "prim_random", "dfs_straight"])
def test_stc_obstacle_grid_valid_and_covers_coarse_component(tree: str):
    grid = np.ones((8, 8), dtype=bool)
    grid[2:4, 2:4] = False
    grid[5, 6] = False  # blocks coarse cell (2, 3)

    start = (0, 0)
    path = plan(grid, start, seed=7, tree=tree)
    metrics = evaluate(grid, start, path)

    assert metrics["valid"] is True
    assert metrics["overlap"] == 0.0
    # 16 total 2x2 blocks minus (1, 1) and (2, 3) = 14 reachable free coarse blocks -> 56 cells.
    assert len(path) == 56
    assert metrics["length"] == 55


def test_stc_odd_dimensions_ignore_trailing_margin():
    grid = np.ones((5, 7), dtype=bool)
    start = (1, 1)
    path = plan(grid, start, seed=0, tree="dfs")
    metrics = evaluate(grid, start, path)

    assert metrics["valid"] is True
    assert metrics["overlap"] == 0.0
    # Coarse grid is 2x3 = 6 blocks -> 24 sub-cells.
    assert len(path) == 24
    assert metrics["length"] == 23


def test_stc_start_outside_free_coarse_walks_to_coarse_and_covers():
    grid = np.zeros((4, 6), dtype=bool)
    # 1-cell corridor from (0, 0) to (0, 2), entering 4x4 room at cols 2..5
    grid[0, 0:2] = True
    grid[0:4, 2:6] = True

    start = (0, 0)
    assert not start_in_free_coarse(grid, start)
    path = plan(grid, start, seed=0, tree="dfs")
    metrics = evaluate(grid, start, path)

    assert path[0] == start
    assert metrics["valid"] is True
    assert metrics["coverage"] == 1.0
    assert metrics["overlap"] == 0.0
    assert len(path) == 18


def test_stc_no_free_coarse_cell_returns_start_only():
    grid = np.ones((1, 5), dtype=bool)
    start = (0, 2)
    path = plan(grid, start, seed=0)
    metrics = evaluate(grid, start, path)

    assert path == [start]
    assert metrics["valid"] is True
    assert metrics["length"] == 0


def test_stc_prim_random_is_deterministic_by_seed():
    grid = np.ones((12, 12), dtype=bool)
    p1 = plan(grid, (0, 0), seed=123, tree="prim_random")
    p2 = plan(grid, (0, 0), seed=123, tree="prim_random")
    p3 = plan(grid, (0, 0), seed=456, tree="prim_random")

    assert p1 == p2
    assert p1 != p3
    assert evaluate(grid, (0, 0), p1)["valid"] is True
    assert evaluate(grid, (0, 0), p3)["valid"] is True


def test_stc_iterative_handles_large_grid_beyond_recursion_limit():
    # 80x80 => 1600 coarse cells (> default 1000 Python recursion limit)
    grid = random_obstacles(80, 80, density=0.05, seed=9)
    start = sample_start(grid, seed=9)
    counters = SimpleNamespace(nodes=None, backtracks=None, astar_calls=None)
    path = plan(grid, start, seed=9, tree="dfs_straight", counters=counters)
    metrics = evaluate(grid, start, path)

    assert metrics["valid"] is True
    assert metrics["overlap"] == 0.0
    assert counters.nodes is not None and counters.nodes >= 1
    assert downsample(grid, 2).sum() >= counters.nodes


def test_stc_invalid_inputs_raise_value_error():
    grid = np.array([[True, False], [True, True]], dtype=bool)
    with pytest.raises(ValueError):
        plan(grid, (0, 1), seed=0)
    with pytest.raises(ValueError):
        plan(grid, (0, 0), seed=0, tree="unknown")


def _assert_no_diagonal_steps(path: list[tuple[int, int]]) -> None:
    unit_steps = set(DIRECTIONS)
    for (r1, c1), (r2, c2) in zip(path, path[1:]):
        dr, dc = r2 - r1, c2 - c1
        assert dr == 0 or dc == 0, f"Diagonal step detected: {(r1, c1)} -> {(r2, c2)}"
        assert (dr, dc) in unit_steps, f"Non-unit step detected: {(r1, c1)} -> {(r2, c2)}"


@pytest.mark.parametrize("tree", ["dfs", "bfs", "prim_random", "dfs_straight"])
def test_stc_empty_4x4_full_coverage_zero_overlap(tree: str):
    grid = np.ones((4, 4), dtype=bool)
    start = (1, 1)
    assert start_in_free_coarse(grid, start)

    path = plan(grid, start, seed=0, tree=tree)
    metrics = evaluate(grid, start, path)

    assert path[0] == start
    _assert_no_diagonal_steps(path)
    assert metrics["valid"] is True
    assert metrics["overlap"] == 0.0
    assert metrics["coverage"] == 1.0
    assert len(path) == int(grid.sum())
    assert metrics["length"] == int(grid.sum()) - 1


@pytest.mark.parametrize("tree", ["dfs", "bfs", "prim_random", "dfs_straight"])
def test_stc_coarse_aligned_obstacles_visit_every_free_cell_once(tree: str):
    # Obstacles occupy whole 2x2 coarse blocks, so every remaining coarse cell has 4 free sub-cells.
    grid = np.ones((8, 8), dtype=bool)
    grid[2:4, 2:4] = False
    grid[4:6, 6:8] = False

    start = (3, 5)
    assert start_in_free_coarse(grid, start)

    path = plan(grid, start, seed=7, tree=tree)
    metrics = evaluate(grid, start, path)

    free_cells = {(int(r), int(c)) for r, c in zip(*np.nonzero(grid))}
    assert path[0] == start
    _assert_no_diagonal_steps(path)
    assert metrics["valid"] is True
    assert metrics["overlap"] == 0.0
    assert metrics["coverage"] == 1.0
    assert len(path) == len(free_cells)
    assert len(set(path)) == len(path)
    assert set(path) == free_cells


@pytest.mark.parametrize("tree", ["dfs", "bfs", "prim_random", "dfs_straight"])
def test_stc_partially_occupied_coarse_excludes_stranded_cells(tree: str):
    grid = np.ones((6, 6), dtype=bool)
    grid[2, 4] = False
    stranded_cells = {(2, 5), (3, 4), (3, 5)}

    start = (1, 1)
    assert start_in_free_coarse(grid, start)

    path = plan(grid, start, seed=11, tree=tree)
    metrics = evaluate(grid, start, path)

    reachable_free = int(component_mask(grid, start).sum())
    coarse_cells_count = int(downsample(grid, 2).sum())

    assert path[0] == start
    _assert_no_diagonal_steps(path)
    assert metrics["valid"] is True
    assert metrics["overlap"] == 0.0
    assert metrics["coverage"] < 1.0
    assert stranded_cells.isdisjoint(path)
    assert len(path) == 4 * coarse_cells_count
    assert metrics["coverage"] == pytest.approx(len(path) / reachable_free)


@pytest.mark.parametrize("tree", ["dfs", "bfs", "prim_random", "dfs_straight"])
def test_stc_same_inputs_are_deterministic(tree: str):
    grid = random_obstacles(10, 10, density=0.1, seed=5)
    start = sample_start(grid, seed=5)

    first = plan(grid, start, seed=99, tree=tree)
    second = plan(grid, start, seed=99, tree=tree)

    assert first == second
    _assert_no_diagonal_steps(first)
    assert evaluate(grid, start, first)["valid"] is True
