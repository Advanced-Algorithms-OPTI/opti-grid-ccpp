import numpy as np
from unittest.mock import patch

from src.algos.bastar import plan, plan_with_stats
from src.eval import evaluate


def _assert_valid(grid, path, start):
    assert path[0] == start
    assert all(grid[cell] for cell in path)
    assert all(
        abs(left[0] - right[0]) + abs(left[1] - right[1]) == 1
        for left, right in zip(path, path[1:])
    )


def test_empty_room_has_full_coverage():
    grid = np.ones((5, 6), dtype=bool)
    path, stats = plan_with_stats(grid, (0, 0), seed=0)
    _assert_valid(grid, path, (0, 0))
    metrics = evaluate(grid, (0, 0), path)
    assert metrics["valid"] is True
    assert metrics["coverage"] == 1
    assert stats.astar_calls == stats.backtracks


def test_u_shape_has_full_coverage_and_uses_backtracking():
    grid = np.zeros((7, 7), dtype=bool)
    grid[1:6, 1] = True
    grid[5, 1:6] = True
    grid[1:6, 5] = True
    path, stats = plan_with_stats(grid, (5, 1), seed=11)
    _assert_valid(grid, path, (5, 1))
    metrics = evaluate(grid, (5, 1), path)
    assert metrics["valid"] is True
    assert metrics["coverage"] == 1
    assert stats.backtracks > 0
    assert stats.astar_calls == stats.backtracks


def _assert_full_component_coverage(grid, start):
    path, _ = plan_with_stats(grid, start, seed=0)
    _assert_valid(grid, path, start)
    metrics = evaluate(grid, start, path)
    assert metrics["valid"] is True
    assert metrics["coverage"] == 1


def test_comb_with_parallel_dead_ends_has_full_coverage():
    grid = np.zeros((9, 13), dtype=bool)
    grid[4, :] = True
    for col in range(1, 12, 2):
        grid[1:5, col] = True
    _assert_full_component_coverage(grid, (4, 0))


def test_spiral_has_full_coverage():
    spiral = [
        [(1, col) for col in range(1, 10)],
        [(row, 9) for row in range(2, 10)],
        [(9, col) for col in range(8, 2, -1)],
        [(row, 3) for row in range(8, 2, -1)],
        [(3, col) for col in range(4, 8)],
        [(row, 7) for row in range(4, 8)],
        [(7, col) for col in range(6, 4, -1)],
        [(6, 5), (5, 5)],
    ]
    cells = [cell for segment in spiral for cell in segment]
    grid = np.zeros((11, 11), dtype=bool)
    for cell in cells:
        grid[cell] = True
    _assert_full_component_coverage(grid, cells[0])


def test_one_cell_wide_corridor_has_full_coverage():
    grid = np.ones((1, 25), dtype=bool)
    _assert_full_component_coverage(grid, (0, 0))


def test_two_rooms_with_one_door_have_full_coverage():
    grid = np.zeros((6, 12), dtype=bool)
    grid[1:5, 1:5] = True
    grid[1:5, 7:11] = True
    grid[3, 5:8] = True
    _assert_full_component_coverage(grid, (3, 1))


def test_random_small_grids_cover_the_start_component():
    for seed in (2, 7, 19):
        rng = np.random.default_rng(seed)
        grid = rng.random((7, 8)) > 0.3
        grid[0, 0] = True
        _assert_full_component_coverage(grid, (0, 0))


def test_plan_keeps_the_common_planner_signature():
    grid = np.ones((3, 3), dtype=bool)
    path = plan(grid, (0, 0), seed=123)
    _assert_valid(grid, path, (0, 0))


def test_plan_does_not_read_profiling_clock_and_matches_profiled_path():
    grid = np.ones((5, 7), dtype=bool)
    with patch("src.algos.bastar.perf_counter_ns", side_effect=AssertionError("clock read")) as clock:
        path = plan(grid, (0, 0), seed=0)
    profiled_path, _ = plan_with_stats(grid, (0, 0), seed=0)
    assert path == profiled_path
    assert clock.call_count == 0
