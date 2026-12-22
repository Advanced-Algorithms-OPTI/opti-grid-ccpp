import numpy as np
import pytest

from src.algos import baseline, bastar, wavefront
from src.eval import evaluate
from src.exact.cover_ilp import MAX_EXACT_CELLS, lower_bound, optimality_gap, solve_cover
from src.grid import random_obstacles


def make_grid(*rows: str) -> np.ndarray:
    return np.array([[char == "." for char in row] for row in rows], dtype=bool)


def test_empty_4x4_from_a_corner_matches_the_hand_count():
    # A snake visits 16 cells in 15 steps and no walk can do better than N - 1.
    result = solve_cover(np.ones((4, 4), dtype=bool), (0, 0))
    assert result.optimal
    assert result.length == 15
    assert result.cells == 16
    assert result.lower_bound == 15


def test_3x3_from_the_centre_needs_no_revisit():
    result = solve_cover(np.ones((3, 3), dtype=bool), (1, 1))
    assert (result.optimal, result.length) == (True, 8)


def test_plus_shape_pays_for_going_back_to_the_centre():
    plus = make_grid("#.#", "...", "#.#")
    result = solve_cover(plus, (1, 1))
    # Three arms are visited and left again (2 steps each), the last arm ends the walk: 2 * 3 + 1.
    assert (result.optimal, result.length) == (True, 7)
    assert lower_bound(plus, (1, 1)) == 4


def test_corridor_from_the_middle_walks_to_one_end_and_back_across():
    result = solve_cover(make_grid("....."), (0, 2))
    assert (result.optimal, result.length) == (True, 6)


def test_walls_force_the_detour_through_the_door():
    rooms = make_grid("..#..", "..#..", ".....")
    result = solve_cover(rooms, (0, 0))
    path = baseline.greedy_nearest(rooms, (0, 0), 0)
    assert result.optimal
    assert evaluate(rooms, (0, 0), path)["length"] >= result.length


def test_single_cell_component_has_length_zero():
    result = solve_cover(make_grid(".#."), (0, 0))
    assert (result.optimal, result.length, result.lower_bound) == (True, 0, 0)


def test_unreachable_cells_are_not_counted():
    result = solve_cover(make_grid("...#.."), (0, 0))
    assert (result.cells, result.length) == (3, 2)


def test_timeout_is_reported_as_not_optimal_and_never_as_l_star():
    grid = random_obstacles(10, 10, 0.1, 1)
    start = tuple(int(v) for v in np.argwhere(grid)[0])
    result = solve_cover(grid, start, timeout_s=1e-6)
    assert not result.optimal
    assert result.length is None
    assert result.lower_bound >= lower_bound(grid, start)


def test_grid_above_the_cell_limit_is_refused_but_still_has_a_bound():
    grid = np.ones((12, 12), dtype=bool)
    assert 144 > MAX_EXACT_CELLS
    with pytest.raises(ValueError):
        solve_cover(grid, (0, 0))
    assert lower_bound(grid, (0, 0)) == 143


def test_gap_formula():
    assert optimality_gap(18, 15) == pytest.approx(0.2)
    assert optimality_gap(15, 15) == 0.0
    assert optimality_gap(0, 0) == 0.0
    with pytest.raises(ValueError):
        optimality_gap(3, 0)


@pytest.mark.parametrize("seed", range(6))
def test_no_covering_path_is_shorter_than_l_star(seed):
    grid = random_obstacles(6, 6, 0.2, seed)
    start = tuple(int(v) for v in np.argwhere(grid)[0])
    exact = solve_cover(grid, start, timeout_s=30)
    assert exact.optimal
    paths = [
        wavefront.plan(grid, start, seed),
        baseline.greedy_nearest(grid, start, seed),
        bastar.plan(grid, start, seed),
    ]
    for path in paths:
        metrics = evaluate(grid, start, path)
        if metrics["valid"] and metrics["coverage"] == 1.0:
            assert metrics["length"] >= exact.length
    assert exact.length >= exact.cells - 1
