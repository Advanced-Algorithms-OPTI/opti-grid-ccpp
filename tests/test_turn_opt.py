import csv
import random
from pathlib import Path

import numpy as np
import pytest

from experiments.e4a_turn_opt import REDUCTION_COLUMNS, run_turn_opt
from src.algos import stc
from src.api import Planner, SearchCounters
from src.eval import evaluate
from src.ext import turn_opt
from src.grid import random_obstacles, sample_start, start_in_free_coarse


def test_turn_opt_matches_planner_protocol():
    planner: Planner = turn_opt.plan
    grid = np.ones((8, 8), dtype=bool)
    path = planner(grid, (0, 0), 0)
    metrics = evaluate(grid, (0, 0), path)
    assert path[0] == (0, 0)
    assert metrics["valid"] is True
    assert metrics["coverage"] == 1.0
    assert metrics["overlap"] == 0.0


@pytest.mark.parametrize("method", ["hill_climbing", "simulated_annealing"])
@pytest.mark.parametrize("baseline_tree", ["dfs", "bfs", "prim_random", "dfs_straight"])
def test_turn_opt_valid_preserves_coverage_and_never_worsens_turns(
    method: str, baseline_tree: str
):
    grid = random_obstacles(16, 16, density=0.05, seed=3)
    start = sample_start(grid, seed=3)
    counters = SearchCounters()

    base_path = stc.plan(grid.copy(), start, seed=3, tree=baseline_tree)
    opt_path = turn_opt.plan(
        grid.copy(),
        start,
        seed=3,
        baseline_tree=baseline_tree,
        method=method,
        budget=40,
        counters=counters,
    )

    base_metrics = evaluate(grid, start, base_path)
    opt_metrics = evaluate(grid, start, opt_path)

    assert opt_metrics["valid"] is True
    assert opt_metrics["overlap"] == 0.0
    assert opt_metrics["coverage"] == pytest.approx(base_metrics["coverage"])
    assert opt_metrics["length"] == base_metrics["length"]
    assert (opt_metrics["turns90"] + opt_metrics["turns180"]) <= (
        base_metrics["turns90"] + base_metrics["turns180"]
    )
    assert counters.nodes is not None and counters.nodes >= 1


def test_turn_opt_is_deterministic_and_does_not_call_global_random(
    monkeypatch: pytest.MonkeyPatch,
):
    def _forbid(*_args, **_kwargs):
        raise AssertionError("turn_opt must not use global random")

    monkeypatch.setattr(random, "random", _forbid)
    monkeypatch.setattr(random, "randint", _forbid)
    monkeypatch.setattr(random, "randrange", _forbid)
    monkeypatch.setattr(random, "choice", _forbid)

    grid = random_obstacles(16, 16, density=0.05, seed=11)
    start = sample_start(grid, seed=11)

    p1 = turn_opt.plan(grid, start, seed=42, budget=30)
    p2 = turn_opt.plan(grid, start, seed=42, budget=30)
    assert p1 == p2


def test_turn_opt_budget_zero_matches_baseline():
    grid = random_obstacles(12, 12, density=0.05, seed=5)
    start = sample_start(grid, seed=5)
    base_path = stc.plan(grid, start, seed=5, tree="dfs_straight")
    opt_path = turn_opt.plan(grid, start, seed=5, baseline_tree="dfs_straight", budget=0)
    assert opt_path == base_path


def test_turn_opt_rebuilds_subcell_cycle_on_every_evaluation(monkeypatch: pytest.MonkeyPatch):
    calls = [0]
    real_build = turn_opt._build_subcell_graph

    def spy_build(tree_dirs):
        calls[0] += 1
        return real_build(tree_dirs)

    monkeypatch.setattr(turn_opt, "_build_subcell_graph", spy_build)

    grid = np.ones((8, 8), dtype=bool)
    budget = 15
    path = turn_opt.plan(grid, (0, 0), seed=0, budget=budget)
    assert evaluate(grid, (0, 0), path)["valid"] is True
    assert calls[0] == 1 + budget


def test_turn_opt_scores_closed_cycle():
    grid = np.ones((6, 6), dtype=bool)
    start = (0, 2)
    base = turn_opt.plan(grid, start, seed=3, budget=0)
    opt = turn_opt.plan(grid, start, seed=3, budget=40)

    def turns(path):
        metrics = evaluate(grid, start, path)
        assert metrics["valid"]
        return metrics["turns90"] + metrics["turns180"]

    assert turns(base) == turns(opt) == 12
    assert turns(base + base[:2]) == 14
    assert turns(opt + opt[:2]) == 12
    assert len(opt) == len(set(opt)) == 36


def test_turn_opt_handles_prefix_single_coarse_and_no_coarse():
    # Prefix outside free coarse block
    grid_corr = np.zeros((4, 6), dtype=bool)
    grid_corr[0, 0:2] = True
    grid_corr[0:4, 2:6] = True
    assert not start_in_free_coarse(grid_corr, (0, 0))
    path_corr = turn_opt.plan(grid_corr, (0, 0), seed=0, budget=10)
    m_corr = evaluate(grid_corr, (0, 0), path_corr)
    assert m_corr["valid"] is True and m_corr["coverage"] == 1.0

    # Single 2x2 coarse cell (no edges to swap)
    grid_2x2 = np.ones((2, 2), dtype=bool)
    path_2x2 = turn_opt.plan(grid_2x2, (0, 0), seed=0, budget=10)
    assert evaluate(grid_2x2, (0, 0), path_2x2)["coverage"] == 1.0

    # No free 2x2 coarse cell
    grid_1x5 = np.ones((1, 5), dtype=bool)
    assert turn_opt.plan(grid_1x5, (0, 2), seed=0, budget=10) == [(0, 2)]


def test_turn_opt_validates_inputs():
    grid = np.array([[True, False], [True, True]], dtype=bool)
    with pytest.raises(ValueError):
        turn_opt.plan(grid, (-1, 0), seed=0)
    with pytest.raises(ValueError):
        turn_opt.plan(grid, (0, 1), seed=0)
    with pytest.raises(ValueError):
        turn_opt.plan(grid, (0, 0), seed=0, baseline_tree="bad")
    with pytest.raises(ValueError):
        turn_opt.plan(grid, (0, 0), seed=0, method="bad")
    with pytest.raises(ValueError):
        turn_opt.plan(grid, (0, 0), seed=0, budget=-1)


def test_e4a_turn_opt_experiment_writes_t33_and_reduction_tables(tmp_path: Path):
    outputs = run_turn_opt(
        tmp_path,
        baseline_tree="dfs_straight",
        method="hill_climbing",
        budget=15,
        seeds=[0, 1, 2],
        densities=[0.0, 0.05],
        side=16,
    )

    expected_keys = {
        "runs_csv",
        "summary_csv",
        "pairwise_csv",
        "summary_md",
        "pairwise_md",
        "reduction_csv",
        "reduction_md",
    }
    assert set(outputs) == expected_keys
    for path in outputs.values():
        assert path.exists()
        assert path.stat().st_size > 0

    with outputs["reduction_csv"].open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == REDUCTION_COLUMNS
        red_rows = list(reader)
    assert len(red_rows) == 2
    assert all(r["n_paired"] == "3" for r in red_rows)
    assert all(float(r["median_reduction_pct"]) >= 0.0 for r in red_rows)


def test_e4a_turn_opt_continues_when_instance_has_no_free_cell(tmp_path: Path):
    outputs = run_turn_opt(tmp_path, side=2, densities=[0.9], seeds=[0, 1], budget=5)

    with outputs["runs_csv"].open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 4
    assert sum(r["error"] != "" for r in rows) == 2
    assert sum(r["valid"] == "true" for r in rows) == 2
