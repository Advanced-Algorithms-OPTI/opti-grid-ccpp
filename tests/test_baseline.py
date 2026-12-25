import numpy as np
import pytest

from src.algos.baseline import boustrophedon, greedy_nearest
from src.api import SearchCounters
from src.eval import evaluate
from src.grid import random_obstacles
from src.grid.maps import component_mask

PLANNERS = [boustrophedon, greedy_nearest]


def make_grid(*rows: str) -> np.ndarray:
    return np.array([[char == "." for char in row] for row in rows], dtype=bool)


TWO_ROOMS = make_grid(
    "..#..",
    "..#..",
    ".....",
    "..#..",
    "..#..",
)


@pytest.mark.parametrize("planner", PLANNERS)
def test_empty_grid_gives_a_valid_path_from_start(planner):
    grid = np.ones((5, 6), dtype=bool)
    path = planner(grid, (0, 0), 0)
    assert path[0] == (0, 0)
    assert evaluate(grid, (0, 0), path)["valid"]


@pytest.mark.parametrize("planner", PLANNERS)
def test_empty_grid_from_the_corner_is_fully_covered(planner):
    grid = np.ones((5, 6), dtype=bool)
    assert evaluate(grid, (0, 0), planner(grid, (0, 0), 0))["coverage"] == 1.0


def test_zigzag_follows_rows_and_alternates_direction():
    grid = np.ones((3, 3), dtype=bool)
    assert boustrophedon(grid, (0, 0), 0) == [
        (0, 0), (0, 1), (0, 2), (1, 2), (1, 1), (1, 0), (2, 0), (2, 1), (2, 2),
    ]


def test_zigzag_never_enters_a_blocked_cell_or_repeats_a_cell():
    for seed in range(20):
        grid = random_obstacles(12, 12, 0.25, seed)
        starts = np.argwhere(grid)
        start = (int(starts[0][0]), int(starts[0][1]))
        path = boustrophedon(grid, start, seed)
        assert all(grid[cell] for cell in path)
        metrics = evaluate(grid, start, path)
        assert metrics["valid"]
        assert metrics["overlap"] == 0.0


def test_zigzag_does_not_cross_a_wall():
    grid = make_grid(
        "..#..",
        "..#..",
        "..#..",
    )
    path = boustrophedon(grid, (0, 0), 0)
    assert all(cell[1] < 2 for cell in path)
    assert evaluate(grid, (0, 0), path)["valid"]


def test_zigzag_skips_what_it_cannot_reach_without_backtracking():
    grid = make_grid(
        "....",
        "###.",
        "....",
    )
    path = boustrophedon(grid, (0, 0), 0)
    # Row 1 is walled on the left, so the sweep reverses twice and runs off the edge at (2, 3).
    assert path == [(0, 0), (0, 1), (0, 2), (0, 3), (1, 3), (2, 3)]
    metrics = evaluate(grid, (0, 0), path)
    assert metrics["valid"]
    assert metrics["coverage"] == pytest.approx(6 / 9)
    assert metrics["overlap"] == 0.0


def test_greedy_covers_two_rooms_joined_by_one_door():
    path = greedy_nearest(TWO_ROOMS, (0, 0), 0)
    metrics = evaluate(TWO_ROOMS, (0, 0), path)
    assert metrics["valid"]
    assert metrics["coverage"] == 1.0


@pytest.mark.parametrize("seed", range(8))
def test_greedy_covers_the_component_on_random_maps(seed):
    grid = random_obstacles(14, 14, 0.2, seed)
    start = tuple(int(v) for v in np.argwhere(grid)[0])
    metrics = evaluate(grid, start, greedy_nearest(grid, start, seed))
    assert metrics["valid"]
    assert metrics["coverage"] == 1.0


def test_greedy_stays_inside_its_own_component():
    grid = make_grid("..#..")
    path = greedy_nearest(grid, (0, 0), 0)
    assert path == [(0, 0), (0, 1)]


def test_greedy_is_deterministic_and_ignores_seed():
    grid = random_obstacles(10, 10, 0.2, 3)
    start = tuple(int(v) for v in np.argwhere(grid)[0])
    assert greedy_nearest(grid, start, 1) == greedy_nearest(grid, start, 99)


def test_greedy_path_is_within_the_fuse():
    grid = random_obstacles(12, 12, 0.3, 5)
    start = tuple(int(v) for v in np.argwhere(grid)[0])
    size = int(component_mask(grid, start).sum())
    assert len(greedy_nearest(grid, start, 0)) - 1 <= 10 * size


def test_greedy_counters_keep_zero_when_nothing_was_searched():
    counters = SearchCounters()
    greedy_nearest(make_grid("....."), (0, 0), 0, counters=counters)
    assert counters.backtracks == 0
    assert counters.nodes == 0
    assert counters.astar_calls is None


@pytest.mark.parametrize("planner", PLANNERS)
def test_single_free_cell(planner):
    grid = make_grid("###", "#.#", "###")
    assert planner(grid, (1, 1), 0) == [(1, 1)]


@pytest.mark.parametrize("planner", PLANNERS)
def test_blocked_start_is_rejected(planner):
    with pytest.raises(ValueError):
        planner(make_grid(".#"), (0, 1), 0)
