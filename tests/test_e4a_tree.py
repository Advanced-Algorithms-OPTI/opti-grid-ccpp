import csv
import random
from pathlib import Path

import numpy as np
import pytest

from experiments import e4a_tree
from experiments.e4a_tree import PRIMARY_METRICS, RUN_COLUMNS, STRATEGIES, density_family, run_e4a
from src.algos import stc


def test_e4a_runs_and_generates_t33_tables(tmp_path: Path):
    seeds = [0, 1, 2, 3, 4]
    densities = [0.0, 0.05]
    outputs = run_e4a(tmp_path, seeds=seeds, densities=densities, side=16)

    expected_keys = {"runs_csv", "summary_csv", "pairwise_csv", "summary_md", "pairwise_md"}
    assert set(outputs) == expected_keys
    for path in outputs.values():
        assert path.exists()
        assert path.stat().st_size > 0

    with outputs["runs_csv"].open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == RUN_COLUMNS
        rows = list(reader)

    assert len(rows) == len(densities) * len(seeds) * len(STRATEGIES)

    by_instance: dict[tuple[str, str], dict[str, dict[str, str]]] = {}
    for row in rows:
        assert row["valid"] == "true"
        assert int(row["turns"]) == int(row["turns90"]) + int(row["turns180"])
        by_instance.setdefault((row["family"], row["seed"]), {})[row["algo"]] = row

    for (_family, _seed), algo_map in by_instance.items():
        assert set(algo_map) == set(STRATEGIES)
        coverages = {float(r["coverage"]) for r in algo_map.values()}
        assert len(coverages) == 1

    with outputs["summary_csv"].open(newline="", encoding="utf-8") as handle:
        summary_rows = list(csv.DictReader(handle))
    assert len(summary_rows) == len(densities) * len(STRATEGIES) * len(PRIMARY_METRICS)
    assert {r["family"] for r in summary_rows} == {density_family(d, 16) for d in densities}

    with outputs["pairwise_csv"].open(newline="", encoding="utf-8") as handle:
        pairwise_rows = list(csv.DictReader(handle))
    # 4 choose 2 = 6 pairs per (density, metric)
    assert len(pairwise_rows) == len(densities) * 6 * len(PRIMARY_METRICS)
    assert all(r["n_paired"] == str(len(seeds)) for r in pairwise_rows)


@pytest.mark.parametrize("strategy", ["dfs", "bfs", "dfs_straight"])
def test_non_random_strategies_never_call_rng(monkeypatch: pytest.MonkeyPatch, strategy: str):
    def _forbid(*_args, **_kwargs):
        raise AssertionError(f"{strategy} must not call RNG")

    monkeypatch.setattr(np.random, "default_rng", _forbid)
    monkeypatch.setattr(random, "random", _forbid)
    monkeypatch.setattr(random, "randint", _forbid)
    monkeypatch.setattr(random, "randrange", _forbid)
    monkeypatch.setattr(random, "choice", _forbid)

    grid = np.ones((12, 12), dtype=bool)
    p1 = stc.plan(grid, (0, 0), seed=0, tree=strategy)
    p2 = stc.plan(grid, (0, 0), seed=99, tree=strategy)
    assert p1 == p2


def test_prim_random_uses_instance_seed():
    grid = np.ones((12, 12), dtype=bool)
    p1 = stc.plan(grid, (0, 0), seed=7, tree="prim_random")
    p2 = stc.plan(grid, (0, 0), seed=7, tree="prim_random")
    p3 = stc.plan(grid, (0, 0), seed=8, tree="prim_random")
    assert p1 == p2
    assert p1 != p3


def test_e4a_fractional_densities_have_distinct_family_keys(tmp_path: Path):
    outputs = run_e4a(tmp_path, densities=[0.101, 0.104], seeds=[0, 1], side=32)

    with outputs["runs_csv"].open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len({r["family"] for r in rows}) == 2

    with outputs["pairwise_csv"].open(newline="", encoding="utf-8") as handle:
        pairwise_rows = list(csv.DictReader(handle))
    assert len(pairwise_rows) == 24
    assert all(r["n_paired"] == "2" for r in pairwise_rows)


def test_e4a_continues_when_instance_has_no_free_cell(tmp_path: Path):
    outputs = run_e4a(tmp_path, side=2, densities=[0.9], seeds=[0, 1])

    with outputs["runs_csv"].open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 8
    expected_order = [(strategy, str(seed)) for strategy in STRATEGIES for seed in (0, 1)]
    assert [(r["algo"], r["seed"]) for r in rows] == expected_order

    seed0_rows = [r for r in rows if r["seed"] == "0"]
    seed1_rows = [r for r in rows if r["seed"] == "1"]
    assert len(seed0_rows) == 4
    assert all(r["error"] != "" and r["valid"] == "" and r["coverage"] == "" for r in seed0_rows)
    assert len(seed1_rows) == 4
    assert all(r["error"] == "" and r["valid"] == "true" for r in seed1_rows)

    with outputs["summary_csv"].open(newline="", encoding="utf-8") as handle:
        summary_rows = list(csv.DictReader(handle))
    assert all(r["n_error"] == "1" for r in summary_rows)

    with outputs["pairwise_csv"].open(newline="", encoding="utf-8") as handle:
        pairwise_rows = list(csv.DictReader(handle))
    assert all(r["n_paired"] == "1" for r in pairwise_rows)


@pytest.mark.parametrize("eval_fails", [False, True])
def test_e4a_runtime_excludes_grid_copy_and_evaluator(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, eval_fails: bool
):
    clock = [0.0]

    def fake_perf_counter() -> float:
        return clock[0]

    class TimedGrid:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = arr

        def copy(self) -> np.ndarray:
            clock[0] += 5.0
            return self._arr.copy()

        def __getattr__(self, name: str):
            return getattr(self._arr, name)

    real_plan = stc.plan
    real_eval = e4a_tree.evaluate

    def fake_random_obstacles(h: int, w: int, density: float, seed: int):
        return TimedGrid(np.ones((h, w), dtype=bool))

    def fake_sample_start(grid, seed: int):
        return (0, 0)

    def fake_in_coarse(grid, start):
        return True

    def fake_plan(grid, start, seed: int, tree: str, counters=None):
        clock[0] += 2.0
        return real_plan(grid, start, seed=seed, tree=tree, counters=counters)

    def fake_eval(grid, start, path):
        clock[0] += 3.0
        if eval_fails:
            raise RuntimeError("boom in eval")
        return real_eval(grid._arr, start, path)

    monkeypatch.setattr(e4a_tree.time, "perf_counter", fake_perf_counter)
    monkeypatch.setattr(e4a_tree, "random_obstacles", fake_random_obstacles)
    monkeypatch.setattr(e4a_tree, "sample_start", fake_sample_start)
    monkeypatch.setattr(e4a_tree, "start_in_free_coarse", fake_in_coarse)
    monkeypatch.setattr(e4a_tree.stc, "plan", fake_plan)
    monkeypatch.setattr(e4a_tree, "evaluate", fake_eval)

    outputs = run_e4a(tmp_path, side=4, densities=[0.0], seeds=[0])

    with outputs["runs_csv"].open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 4
    for row in rows:
        assert float(row["runtime_s"]) == pytest.approx(2.0)
        if eval_fails:
            assert "RuntimeError: boom in eval" in row["error"]
            assert row["valid"] == ""
        else:
            assert row["error"] == ""
            assert row["valid"] == "true"
