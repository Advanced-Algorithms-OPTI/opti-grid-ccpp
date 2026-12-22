import numpy as np

from src.algos.astar import astar
from src.algos.bastar import plan_with_stats
from src.eval import evaluate
from src.ext.turn_astar import astar_with_turn_penalty


def _pairs_from_t21():
    grid_open = np.ones((4, 5), dtype=bool)
    yield grid_open, (0, 0), (3, 4)

    grid_walls = np.array(
        [
            [True, True, False, True],
            [False, True, False, True],
            [True, True, True, True],
        ],
        dtype=bool,
    )
    yield grid_walls, (0, 0), (0, 3)

    rng = np.random.default_rng(17)
    for _ in range(20):
        grid = rng.random((4, 4)) > 0.25
        grid[0, 0] = True
        grid[-1, -1] = True
        yield grid, (0, 0), (3, 3)

    grid_blocked_goal = np.array([[True, False]], dtype=bool)
    yield grid_blocked_goal, (0, 0), (0, 1)
    grid_unreachable = np.array([[True, False], [False, True]], dtype=bool)
    yield grid_unreachable, (0, 0), (1, 1)


def test_zero_turn_penalty_matches_existing_astar_lengths_on_t21_pairs():
    for grid, start, goal in _pairs_from_t21():
        baseline, _ = astar(grid, start, goal)
        weighted, _ = astar_with_turn_penalty(grid, start, goal, 0.0)
        assert (None if baseline is None else len(baseline)) == (
            None if weighted is None else len(weighted)
        )


def test_turn_penalty_rejects_negative_values():
    grid = np.ones((2, 2), dtype=bool)
    try:
        astar_with_turn_penalty(grid, (0, 0), (1, 1), -0.1)
    except ValueError:
        pass
    else:
        raise AssertionError("negative penalty should be rejected")


def test_previous_direction_is_included_in_turn_cost_search():
    grid = np.ones((3, 3), dtype=bool)
    path, _ = astar_with_turn_penalty(
        grid, (1, 1), (1, 2), 2.0, previous_direction=(-1, 0)
    )
    assert path == [(1, 1), (1, 2)]


def test_astar_heuristic_zero_is_used_when_turn_penalty_is_enabled():
    grid = np.ones((4, 4), dtype=bool)
    _, zero_stats = plan_with_stats(
        grid, (2, 1), seed=0, turn_penalty=2, astar_heuristic="zero"
    )
    _, manhattan_stats = plan_with_stats(
        grid, (2, 1), seed=0, turn_penalty=2, astar_heuristic="manhattan"
    )
    assert zero_stats.astar_expanded == 4
    assert manhattan_stats.astar_expanded == 3


def test_turn_penalty_replans_to_frontier_selected_by_path_length():
    grid = np.array([[1, 0, 1], [1, 1, 1], [1, 1, 1]], dtype=bool)
    path, stats = plan_with_stats(
        grid,
        (2, 2),
        seed=0,
        backtracking_selection="astar_path_length",
        turn_penalty=2,
    )
    assert path[5:8] == [(2, 1), (2, 2), (1, 2)]
    assert stats.astar_calls == 5
    assert evaluate(grid, (2, 2), path)["coverage"] == 1


def test_turn_penalty_replans_selected_frontier_using_weighted_cost():
    grid = np.array([[1, 0, 1], [1, 1, 1], [1, 1, 1]], dtype=bool)
    path, stats = plan_with_stats(
        grid,
        (2, 2),
        seed=0,
        backtracking_selection="astar_path_length",
        turn_penalty=2.0,
    )
    assert path[5:8] == [(2, 1), (2, 2), (1, 2)]
    assert stats.astar_calls == 5
    assert evaluate(grid, (2, 2), path)["coverage"] == 1


def test_turn_penalty_forwards_the_selected_astar_heuristic():
    grid = np.ones((4, 4), dtype=bool)
    _, zero_stats = plan_with_stats(
        grid, (2, 1), seed=0, turn_penalty=2.0, astar_heuristic="zero"
    )
    _, manhattan_stats = plan_with_stats(
        grid, (2, 1), seed=0, turn_penalty=2.0, astar_heuristic="manhattan"
    )
    assert zero_stats.astar_expanded == 4
    assert manhattan_stats.astar_expanded == 3
