import numpy as np
import pytest

from src.algos import wavefront as wavefront_module
from src.algos.wavefront import FUSE_FACTOR, plan, plan_policy_a, wavefront
from src.api import SearchCounters
from src.eval import evaluate


def make_grid(*rows: str) -> np.ndarray:
    return np.array([[char == "." for char in row] for row in rows], dtype=bool)


U_SHAPE = make_grid(
    ".###.",
    ".###.",
    ".###.",
    ".....",
)
COMB = make_grid(
    ".......",
    ".#.#.#.",
    ".#.#.#.",
    ".#.#.#.",
)
TWO_ROOMS = make_grid(
    "...#...",
    "...#...",
    ".......",
    "...#...",
    "...#...",
)
U_START = (3, 2)


def run(grid, start, **options):
    path = plan(grid, start, 0, **options)
    return path, evaluate(grid, start, path)


@pytest.mark.parametrize("grid,start", [(U_SHAPE, U_START), (COMB, (0, 3)), (COMB, (3, 0)), (TWO_ROOMS, (0, 0))])
@pytest.mark.parametrize("tie_break", ["fixed", "keep_heading", "random"])
@pytest.mark.parametrize("goal", ["farthest", "start"])
@pytest.mark.parametrize("direction", ["high", "low"])
def test_policy_b_covers_the_whole_component(grid, start, tie_break, goal, direction):
    path, metrics = run(grid, start, policy="B", tie_break=tie_break, goal=goal, direction=direction)
    assert path[0] == start
    assert metrics["valid"]
    assert metrics["coverage"] == 1.0


def test_policy_a_stops_in_a_dead_end_with_a_valid_path():
    path, metrics = run(U_SHAPE, U_START, policy="A")
    assert metrics["valid"]
    assert metrics["coverage"] < 1.0
    assert wavefront(U_SHAPE, U_START, 0, policy="A").stuck_count == 1


def test_policy_a_never_repeats_a_cell():
    path, metrics = run(COMB, (0, 3), policy="A")
    assert metrics["overlap"] == 0.0


def test_policy_b_pays_for_the_escape_in_length_and_overlap():
    _, metrics_a = run(U_SHAPE, U_START, policy="A")
    _, metrics_b = run(U_SHAPE, U_START, policy="B")
    assert metrics_b["length"] > metrics_a["length"]
    assert metrics_b["overlap"] > 0.0


def test_same_input_and_fixed_tie_break_give_the_same_path():
    first = plan(COMB, (0, 3), 7, tie_break="fixed")
    second = plan(COMB, (0, 3), 7, tie_break="fixed")
    assert first == second


def test_random_tie_break_repeats_for_one_seed_and_is_seeded():
    open_room = np.ones((8, 8), dtype=bool)
    same = [plan(open_room, (3, 3), 11, tie_break="random") for _ in range(2)]
    assert same[0] == same[1]
    assert any(plan(open_room, (3, 3), seed, tie_break="random") != same[0] for seed in range(12, 40))


def test_plan_does_not_touch_global_random_state():
    open_room = np.ones((6, 6), dtype=bool)
    np.random.seed(123)
    expected = np.random.random()
    np.random.seed(123)
    plan(open_room, (1, 1), 5, tie_break="random")
    assert np.random.random() == expected


@pytest.mark.parametrize("corridor,start", [(make_grid("........."), (0, 0)), (make_grid(*["."] * 9), (0, 0))])
def test_keep_heading_adds_no_u_turn_in_a_straight_corridor(corridor, start):
    length = max(corridor.shape) - 1
    _, kept = run(corridor, start, tie_break="keep_heading")
    assert kept["turns180"] == 0
    assert kept["turns90"] == 0
    assert kept["length"] == length


def test_input_grid_is_not_modified():
    grid = COMB.copy()
    plan(grid, (0, 3), 0)
    assert (grid == COMB).all()


def test_single_free_cell_returns_just_the_start():
    grid = make_grid("###", "#.#", "###")
    assert plan(grid, (1, 1), 0) == [(1, 1)]


def test_unreachable_cells_are_ignored():
    grid = make_grid("..#..")
    path, metrics = run(grid, (0, 0))
    assert metrics["valid"]
    assert metrics["coverage"] == 1.0
    assert all(cell[1] < 2 for cell in path)


def test_fuse_is_not_blown_on_an_open_grid():
    result = wavefront(np.ones((6, 6), dtype=bool), (0, 0), 0)
    assert len(result.path) - 1 <= FUSE_FACTOR * 36
    assert not result.fuse_blown


def test_fuse_cuts_the_path_and_flags_it(monkeypatch):
    monkeypatch.setattr(wavefront_module, "FUSE_FACTOR", 1)
    result = wavefront(U_SHAPE, U_START, 0)
    cells = int(U_SHAPE.sum())
    assert result.fuse_blown
    assert len(result.path) - 1 <= cells
    path_is_walk = all(abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 for a, b in zip(result.path, result.path[1:]))
    assert path_is_walk


def test_counters_are_set_for_both_policies_and_astar_stays_blank():
    counters = SearchCounters()
    plan(U_SHAPE, U_START, 0, counters=counters)
    assert counters.nodes > 0
    assert counters.backtracks >= 1
    assert counters.astar_calls is None
    counters_a = SearchCounters()
    plan_policy_a(U_SHAPE, U_START, 0, counters=counters_a)
    assert counters_a.backtracks == 1


def test_clear_path_has_zero_stuck_count_so_zero_is_kept():
    counters = SearchCounters()
    plan(make_grid("....."), (0, 0), 0, counters=counters)
    assert counters.backtracks == 0


def test_times_are_split_between_field_and_escape():
    result = wavefront(U_SHAPE, U_START, 0)
    assert result.field_time_s >= 0.0
    assert result.escape_time_s >= 0.0
    assert wavefront(make_grid("....."), (0, 0), 0).escape_time_s == 0.0


@pytest.mark.parametrize(
    "options",
    [{"goal": "middle"}, {"direction": "up"}, {"tie_break": "best"}, {"policy": "C"}],
)
def test_unknown_option_is_rejected(options):
    with pytest.raises(ValueError):
        plan(COMB, (0, 3), 0, **options)


@pytest.mark.parametrize("start", [(1, 1), (-1, 0), (0, 99)])
def test_start_must_be_a_free_cell_inside_the_grid(start):
    with pytest.raises(ValueError):
        plan(COMB, start, 0)


def test_high_direction_does_not_promise_that_the_goal_is_covered_last():
    grid = make_grid("..", "..")
    path = plan(grid, (0, 0), 0)
    assert evaluate(grid, (0, 0), path)["coverage"] == 1.0
    assert path[2] == (1, 1) and path[-1] == (1, 0)
