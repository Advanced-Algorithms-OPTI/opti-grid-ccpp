import numpy as np

from src.eval import evaluate


def test_straight_walk_has_no_turns_and_no_overlap():
    grid = np.ones((1, 4), dtype=bool)
    path = [(0, 0), (0, 1), (0, 2), (0, 3)]
    metrics = evaluate(grid, (0, 0), path)
    assert metrics["valid"] is True
    assert metrics["length"] == 3
    assert metrics["turns90"] == 0
    assert metrics["turns180"] == 0
    assert metrics["overlap"] == 0
    assert metrics["coverage"] == 1


def test_one_right_angle_counts_as_a_single_90_degree_turn():
    grid = np.ones((2, 2), dtype=bool)
    metrics = evaluate(grid, (0, 0), [(0, 0), (0, 1), (1, 1)])
    assert metrics["valid"] is True
    assert metrics["turns90"] == 1
    assert metrics["turns180"] == 0


def test_reversal_counts_as_one_180_degree_turn():
    grid = np.ones((1, 2), dtype=bool)
    metrics = evaluate(grid, (0, 0), [(0, 0), (0, 1), (0, 0)])
    assert metrics["valid"] is True
    assert metrics["turns180"] == 1
    assert metrics["turns90"] == 0


def test_revisit_overlap_is_one_quarter():
    grid = np.ones((1, 4), dtype=bool)
    path = [(0, 0), (0, 1), (0, 2), (0, 3), (0, 2)]
    metrics = evaluate(grid, (0, 0), path)
    assert metrics["valid"] is True
    assert metrics["overlap"] == 0.25


def test_illegal_steps_are_invalid():
    open_grid = np.ones((2, 3), dtype=bool)
    assert evaluate(open_grid, (0, 0), [(0, 0), (1, 1)])["valid"] is False
    assert evaluate(open_grid, (0, 0), [(0, 0), (0, 2)])["valid"] is False
    assert evaluate(open_grid, (0, 0), [(0, 1), (0, 2)])["valid"] is False

    blocked = np.array([[True, False]], dtype=bool)
    assert evaluate(blocked, (0, 0), [(0, 0), (0, 1)])["valid"] is False


def test_coverage_uses_only_the_component_of_start():
    grid = np.array([[True, True, False, True]], dtype=bool)
    metrics = evaluate(grid, (0, 0), [(0, 0), (0, 1)])
    assert metrics["valid"] is True
    assert metrics["coverage"] == 1


def test_fractional_coordinate_cannot_become_a_unit_step():
    grid = np.ones((1, 2), dtype=bool)
    assert evaluate(grid, (0, 0), [(0, 0), (0, 1.5)])["valid"] is False
