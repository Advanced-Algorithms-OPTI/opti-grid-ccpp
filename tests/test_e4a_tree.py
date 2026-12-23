import csv
import random
from pathlib import Path

import numpy as np
import pytest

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
