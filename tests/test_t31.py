import pytest

from experiments.t31 import bounds, run
from src.stats import load_results


def test_full_coverage_counts_revisits_against_n_minus_one():
    # Three cells in a line starting in the middle. Even the optimum revisits s.
    assert bounds(3, 3, 3) == {"lb": 2, "gap_lb": 0.5, "gap_visited": 0.5}
    assert bounds(4096, 4096, 4095)["gap_lb"] == 0


def test_partial_coverage_is_not_a_solution_even_if_length_exceeds_lb():
    assert bounds(12, 4, 3) == {"lb": 11, "gap_lb": None, "gap_visited": 0}
    assert bounds(4, 3, 4) == {"lb": 3, "gap_lb": None, "gap_visited": 1}


@pytest.mark.parametrize("n", [1, 5])
def test_single_visit_has_no_relative_gap(n):
    assert bounds(n, 1, 0) == {"lb": n - 1, "gap_lb": None, "gap_visited": None}


def test_csv_uses_start_component_and_keeps_failed_rows(tmp_path):
    # Only the left component contains an aligned 2x2 block.
    grid = tmp_path / "split.map"
    grid.write_text("type octile\nheight 2\nwidth 5\nmap\n..@@.\n..@@.\n")
    config = tmp_path / "example.yaml"
    config.write_text(f"""
timeout_s: 2
seeds: [3100]
output: {tmp_path / "example.csv"}
algos:
  - name: failed
    entry: src.runner.stub:plan_fail
  - stub
  - name: stc
    entry: src.algos.stc:plan
maps:
  - family: split
    kind: file
    path: {grid}
    resolution: 1
""")
    failed, partial, full = load_results(run(config))
    assert failed["error"] and failed["gap_lb"] == failed["gap_visited"] == ""
    assert partial["start"] == full["start"]
    assert partial["U"] == "2" and partial["gap_lb"] == ""
    assert float(partial["gap_visited"]) == 0
    assert full["N"] == full["U"] == "4"
    assert full["length"] == full["lb"] == "3"
    assert float(full["gap_lb"]) == 0
