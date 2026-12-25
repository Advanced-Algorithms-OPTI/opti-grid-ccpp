"""Reproduce the length-bound examples in chapter 2 with python -m experiments.t31."""

import csv
from pathlib import Path

from src.grid import component_mask
from src.runner.run import COLUMNS, ROOT, _environment, _load_config, _make_instance, _run_one
from src.stats import load_results, summarize_runs, summary_to_csv


def bounds(n: int, u: int, length: int) -> dict[str, int | float | None]:
    """Relative gaps for a valid walk covering u of n reachable cells."""
    if not 1 <= u <= n or length < u - 1:
        raise ValueError("inconsistent cell counts or length")
    visited_gap = (length - (u - 1)) / (u - 1) if u > 1 else None
    return {"lb": n - 1, "gap_lb": visited_gap if u == n else None, "gap_visited": visited_gap}


def run(config: Path) -> Path:
    algos, maps, seeds, timeout, output = _load_config(config)
    destination = ROOT / output
    destination.parent.mkdir(parents=True, exist_ok=True)
    env = _environment()
    instances = []
    for spec in maps:
        for seed in seeds:
            instance = _make_instance(spec, seed)
            n = None
            if instance.start is not None:
                n = int(component_mask(instance.grid, instance.start).sum())
            instances.append((instance, n))

    with destination.open("w", newline="", encoding="utf-8") as handle:
        fields = [*COLUMNS, "N", "U", "lb", "gap_lb", "gap_visited"]
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for algo in algos:
            for instance, n in instances:
                row = _run_one(algo, instance, timeout, env)
                if row["valid"] == "true" and row["timeout"] == "false" and not row["error"]:
                    # Runner stores coverage to 10 significant digits, ample for 64x64.
                    u = round(float(row["coverage"]) * n)
                    row.update(N=n, U=u, **bounds(n, u, int(row["length"])))
                writer.writerow(row)
    return destination


if __name__ == "__main__":
    raw = run(ROOT / "configs/t31.yaml")
    summary = summarize_runs(load_results(raw), metrics=("coverage", "gap_lb", "gap_visited"))
    print(raw)
    print(summary_to_csv(summary, raw.with_name("t31_summary.csv")))
