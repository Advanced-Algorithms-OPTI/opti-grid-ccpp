import csv

import pytest

from experiments import e5_gap


def rows_for(name):
    instance = next(i for i in e5_gap.INSTANCES if i.name == name)
    return {row["algo"]: row for row in e5_gap.run_instance(instance, 30.0)}


def test_empty_4x4_has_l_star_15_and_a_gap_only_for_complete_paths():
    rows = rows_for("empty-4x4")
    assert {row["optimal_length"] for row in rows.values()} == {15}
    assert rows["stc"]["gap"] == 0
    assert rows["greedy_nearest"]["length"] == 17
    assert rows["greedy_nearest"]["gap"] == pytest.approx(2 / 15)  # (17 - 15) / 15
    assert "gap" not in rows["boustrophedon"]  # covers 3 of 16 cells, so no gap
    assert "gap_to_bound" not in rows["boustrophedon"]


def test_large_instance_gets_the_bound_row_without_a_solver_result():
    rows = rows_for("large-32x32-s1")
    for row in rows.values():
        assert row["kind"] == "bound"
        assert "optimal_length" not in row and "optimal" not in row
        assert row["lower_bound"] == row["cells"] - 1
    assert rows["stc"]["gap_to_covered_bound"] == 0  # STC does not repeat cells it covers


def test_csv_blank_means_not_measured_and_zero_is_kept(tmp_path):
    out = tmp_path / "e5.csv"
    rows = e5_gap.run_instance(next(i for i in e5_gap.INSTANCES if i.name == "empty-4x4"), 30.0)
    e5_gap.write_rows(out, rows)
    parsed = {row["algo"]: row for row in csv.DictReader(out.open())}
    assert parsed["stc"]["gap"] == "0"
    assert parsed["boustrophedon"]["gap"] == ""
    assert list(parsed["stc"]) == list(e5_gap.COLUMNS)


def test_sweep_has_thirty_distinct_small_instances_within_the_exact_limit():
    names = [i.name for i in e5_gap.SWEEP]
    assert len(names) == len(set(names)) == 30
    assert all(i.height * i.width <= 100 for i in e5_gap.SWEEP)


def test_summary_and_comparison_use_only_fully_covered_exact_instances():
    rows = [
        {"instance": "a", "algo": "wavefront_B", "optimal": True, "gap": 0.1},
        {"instance": "b", "algo": "wavefront_B", "optimal": True, "gap": 0.3},
        {"instance": "a", "algo": "greedy_nearest", "optimal": True, "gap": 0.2},
        {"instance": "b", "algo": "greedy_nearest", "optimal": True},  # not fully covered: no gap
        {"instance": "a", "algo": "stc", "optimal": True},
    ]
    summary = {row["algo"]: row for row in e5_gap.summarize(rows)}
    assert summary["wavefront_B"]["n_complete"] == 2 and summary["wavefront_B"]["median_gap"] == pytest.approx(0.2)
    assert summary["greedy_nearest"]["n_complete"] == 1
    assert "median_gap" not in summary["stc"]
    compare = next(r for r in e5_gap.compare(rows) if (r["algo_a"], r["algo_b"]) == ("wavefront_B", "greedy_nearest"))
    assert compare["n_pairs"] == 1  # only instance a is shared


def test_holm_scales_the_smallest_p_value_by_the_number_of_tests():
    assert e5_gap.holm([0.01, None, 0.04, 0.03]) == pytest.approx([0.03, None, 0.06, 0.06])


def _mutate(grid, start, seed):
    grid[0, 1] = False
    return [start]


def _not_a_path(grid, start, seed):
    return None


def _two_cells(monkeypatch, first):
    monkeypatch.setattr(e5_gap, "PLANNERS", {"first": first, "greedy_nearest": e5_gap.baseline.greedy_nearest})
    return e5_gap.run_instance(e5_gap.Instance("pair", 1, 2, 0.0, 0), 30.0)


def test_a_planner_that_edits_its_grid_is_scored_on_the_original_map(monkeypatch):
    bad, good = _two_cells(monkeypatch, _mutate)
    assert bad["coverage"] == 0.5 and bad["covered_cells"] == 1 and "gap" not in bad
    assert good["coverage"] == 1.0 and good["gap"] == 0


def test_a_path_that_cannot_be_evaluated_only_fails_its_own_row(monkeypatch):
    bad, good = _two_cells(monkeypatch, _not_a_path)
    assert bad["error"].startswith("TypeError") and "gap" not in bad and "coverage" not in bad
    assert good["coverage"] == 1.0 and good["gap"] == 0


def test_csv_floats_read_back_exactly():
    assert float(e5_gap._cell(17 / 666)) == 17 / 666
