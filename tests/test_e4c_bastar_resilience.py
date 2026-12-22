import csv
import json
import sys

import experiments.e4c_bastar as e4c_bastar
import pytest
from src.algos.bastar import plan_with_stats as real_plan_with_stats
from src.stats import load_results, compare_pairs, summarize_runs


def _write_room_config(path):
    path.write_text(
        json.dumps(
            {
                "seed": 0,
                "instances": [
                    {"id": "tiny_room", "kind": "room", "height": 1, "width": 2, "start": [0, 0]}
                ],
            }
        ),
        encoding="utf-8",
    )


def _read_rows(path):
    with path.open(encoding="utf-8", newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def test_e4c_writes_each_run_and_continues_after_planner_exception(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    output = tmp_path / "raw.csv"
    _write_room_config(config)
    calls = 0

    def fail_once(grid, start, seed, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("synthetic failure")
        return real_plan_with_stats(grid, start, seed, **kwargs)

    monkeypatch.setattr(e4c_bastar, "plan_with_stats", fail_once)
    monkeypatch.setattr(sys, "argv", ["e4c_bastar.py", "--config", str(config), "--output", str(output)])
    e4c_bastar.main()

    rows = _read_rows(output)
    assert len(rows) == 4
    assert rows[0]["error"].startswith("RuntimeError: synthetic failure")
    assert all(row["error"] == "" for row in rows[1:])
    paired = _read_rows(tmp_path / "e4c_bastar_paired.csv")
    assert len(paired) == 6
    assert all(row["error"] == rows[0]["error"] for row in paired if row["instance_id"] == "tiny_room" and row["algo"] == "default")


def test_e4c_uses_fresh_grid_copy_and_preserves_original_for_evaluator(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    output = tmp_path / "raw.csv"
    _write_room_config(config)
    free_cells_seen = []

    def mutating_planner(grid, start, seed, **kwargs):
        free_cells_seen.append(int(grid.sum()))
        grid[0, 1] = False
        return real_plan_with_stats(grid, start, seed, **kwargs)

    monkeypatch.setattr(e4c_bastar, "plan_with_stats", mutating_planner)
    monkeypatch.setattr(sys, "argv", ["e4c_bastar.py", "--config", str(config), "--output", str(output)])
    e4c_bastar.main()

    rows = _read_rows(output)
    assert free_cells_seen == [2, 2, 2, 2]
    assert len(rows) == 4
    assert all(row["free_cells"] == "2" for row in rows)
    assert all(float(row["coverage"]) == 0.5 for row in rows)
    assert all(row["error"] == "coverage_incomplete" for row in rows)


def test_documented_runtime_and_rank_effect_match_saved_t33_csv():
    rows = load_results(e4c_bastar.ROOT / "results/e4c_bastar_paired.csv")
    comparisons = compare_pairs(
        rows,
        metrics=("runtime_seconds",),
        group_cols=("factor",),
        instance_cols=("instance_id", "seed"),
        holm_scope="per_metric",
    )
    docs = (e4c_bastar.ROOT / "docs/e4c_bastar.md").read_text(encoding="utf-8")
    expected = {
        (row.group_dict()["factor"], row.algo_b): row
        for row in comparisons
    }
    for factor, mode, median, iqr, p_holm, p_text, rank_biserial in (
        ("movement_order", "ablation", "0.000972", "0.000615", 0.9838335812, "0.984", "−0.006"),
        ("backtracking_selection", "ablation", "0.001701", "0.002705", 0.0000006146728992, r"$6.15\times10^{-7}$", "−0.940"),
        ("astar_heuristic", "ablation", "0.000998", "0.000797", 0.5976882949, "0.598", "−0.222"),
    ):
        summary = next(
            row for row in summarize_runs(
                rows, metrics=("runtime_seconds",), group_cols=("factor",)
            )
            if dict(row.group).get("factor") == factor and row.algo == mode
        )
        assert f"{summary.median:.6f} ({summary.iqr:.6f})" == f"{median} ({iqr})"
        result = expected[(factor, mode)]
        assert result.p_holm is not None
        assert result.rank_biserial is not None
        assert f"{result.rank_biserial:+.3f}".replace("-", "−") == rank_biserial
        assert result.p_holm == pytest.approx(p_holm, rel=1e-6)
        assert median in docs and iqr in docs and p_text in docs and rank_biserial in docs
