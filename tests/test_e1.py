import csv
import json

import numpy as np

from experiments import benchmarks, e1_main
from scripts import e1_tables
from src.runner import run as runner
from src.stats import load_results


def test_t12_report_order_and_count_without_movingai(monkeypatch):
    bench = benchmarks.load()
    calls = []

    def build(family, side, seed):
        calls.append((family.name, side, seed))
        if family.kind == "file":
            raise FileNotFoundError("no maps")
        return benchmarks.Instance(family.name, side, seed, np.ones((2, 2), bool), (0, 0))

    monkeypatch.setattr(benchmarks, "make_instance", build)
    cases = list(e1_main.report_instances(bench))
    assert calls == [(f.name, n, seed) for f, n in bench.configs() for seed in bench.seeds["report"]]
    assert len(cases) == bench.count("report") == 420
    assert not set(bench.seeds["tuning"]) & {i.seed for i in cases}
    assert len({(i.family, i.resolution, i.seed) for i in cases}) == len(cases)
    assert {i.resolution for i in cases if i.family == "maze-64"} == {2}
    assert cases[0].error and not cases[-1].error


def test_e1_continues_after_missing_map_and_keeps_pairing(tmp_path, monkeypatch):
    missing = benchmarks.Level(8, benchmarks.ROOT / "data/missing-e1.map", 1)
    bench = benchmarks.Benchmarks(
        (benchmarks.Family("room", "file", levels=(missing,)),
         benchmarks.Family("random10", "random", 0.1)),
        (8,), {"report": (8, 5), "tuning": (12,)},
    )
    monkeypatch.setattr(benchmarks, "load", lambda _: bench)
    path = e1_main.run(tmp_path / "cfg.yaml", tmp_path / "e1.csv")
    rows = load_results(path)
    assert tuple(rows[0]) == runner.COLUMNS
    assert [(r["algo"], r["family"], r["seed"]) for r in rows] == [
        (a, f, s) for a in e1_tables.PLANNERS for f in ("room-8", "random10-8") for s in ("8", "5")
    ]
    for row in rows:
        if row["family"] == "room-8":
            assert row["error"] and not row["coverage"] and not row["runtime_s"]
        else:
            assert row["valid"] == "true" and row["start"] and not row["error"]
    for seed in ("8", "5"):
        assert len({r["start"] for r in rows if r["seed"] == seed and r["family"] == "random10-8"}) == 1
    meta = json.loads(path.with_suffix(".json").read_text())
    assert meta["seeds"] == [8, 5] and meta["repeats"] == 5
    assert meta["libraries"] == rows[0]["libraries"]


def test_repeats_time_plan_only_and_keep_the_original_grid(monkeypatch):
    calls = []
    clock = iter([0, 1, 2, 4, 5, 8, 10, 16, 20, 27])

    def plan(grid, start, seed):
        calls.append(int(grid.sum()))
        grid[:] = False
        return [start]

    monkeypatch.setattr(runner, "load_entry", lambda _: plan)
    monkeypatch.setattr(runner.time, "perf_counter", lambda: next(clock))
    parent, child = runner._process_context().Pipe(duplex=False)
    runner._worker(child, "planner", np.ones((1, 2), bool), (0, 0), 8, 5)
    assert parent.recv()["phase"] == "ready"
    row = parent.recv()
    parent.close()
    assert calls == [2] * 5
    assert row["runtime_s"] == 3 and row["metrics"]["coverage"] == 0.5


def test_e1_summaries_plots_and_pairs_use_the_same_valid_samples(tmp_path):
    rows = []
    for family, offset in [("random10-32", 0), ("random20-32", 100)]:
        for algo in ["stc", "bastar"]:
            for seed, value in enumerate([1, 2, 3, 6, 7, 80, 90, 100]):
                row = dict(algo=algo, family=family, resolution="1", seed=seed, start="0,0",
                           turns90=value - 1 + offset, turns180=1, length=20, coverage=0.5,
                           runtime_s=0.1, overlap=0, valid=True, timeout=False, error="")
                if algo == "stc":
                    if seed == 5:
                        row.update(valid=False)
                    if seed == 6:
                        row.update(error="failed")
                    if seed == 7:
                        row.update(timeout=True, error="timeout")
                    if seed == 0:
                        row.update(runtime_s="")
                rows.append(row)
    source = tmp_path / "e1.csv"
    with source.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    e1_tables.write_report(source, tmp_path)
    summary = load_results(tmp_path / "summary.csv")
    turns = [r for r in summary if r["algo"] == "stc" and r["metric"] == "turns"]
    assert [r["median"] for r in turns] == ["3", "103"]
    assert [turns[0][k] for k in ("q25", "q75", "iqr", "n", "n_invalid", "n_error", "n_timeout")] == [
        "2", "6", "4", "5", "1", "1", "1"]
    plot_data = e1_tables.samples(e1_tables.prepare(load_results(source)), "runtime_s")
    assert plot_data["random10-32", "1"]["stc"] == [100] * 4
    pairs = load_results(tmp_path / "pairwise.csv")
    assert all(int(r["n_paired"]) == (4 if r["metric"] == "runtime_s" else 5) for r in pairs)
    assert all((tmp_path / f"{m}.png").stat().st_size > 0 for m in e1_tables.METRICS)
    assert "3 (4)" in (tmp_path / "summary.md").read_text(encoding="utf-8")
