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
