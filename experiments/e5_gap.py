"""E5: optimality gap against the exact CP-SAT solution (small maps) or the N - 1 bound (large maps).

Run from the repo root::

    python -m experiments.e5_gap --output results/e5_gap.csv --timeout 60

Small instances get ``L*`` from ``src.exact.cover_ilp``. A gap is written only
for a valid path with coverage 1, since a path that skips cells is not
comparable. Large instances get one row per planner against the lower bound
``cells - 1`` (``gap_to_bound``, full coverage only) and, because STC may skip
odd edges, also against ``covered_cells - 1`` (``gap_to_covered_bound``). Blank means "not measured"; a measured 0 stays 0.
"""

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from src.algos import baseline, bastar, stc, wavefront
from src.eval import evaluate
from src.exact.cover_ilp import DEFAULT_TIMEOUT_S, MAX_EXACT_CELLS, lower_bound, optimality_gap, solve_cover
from src.grid import random_obstacles, sample_start

COLUMNS = (
    "instance", "kind", "cells", "start", "algo", "valid", "coverage", "length",
    "optimal_length", "optimal", "solver_status", "solve_time_s", "gap",
    "lower_bound", "gap_to_bound", "covered_cells", "gap_to_covered_bound", "error",
)

PLANNERS = {
    "stc": stc.plan,
    "wavefront_B": wavefront.plan,
    "wavefront_A": wavefront.plan_policy_a,
    "bastar": bastar.plan,
    "boustrophedon": baseline.boustrophedon,
    "greedy_nearest": baseline.greedy_nearest,
}


@dataclass(frozen=True)
class Instance:
    name: str
    height: int
    width: int
    density: float
    seed: int


INSTANCES = (
    Instance("empty-4x4", 4, 4, 0.0, 0),
    Instance("empty-6x6", 6, 6, 0.0, 0),
    Instance("empty-8x8", 8, 8, 0.0, 0),
    Instance("obstacles-8x8-s1", 8, 8, 0.15, 1),
    Instance("obstacles-8x8-s2", 8, 8, 0.15, 2),
    Instance("obstacles-10x10-s3", 10, 10, 0.15, 3),
    Instance("large-32x32-s1", 32, 32, 0.1, 1),
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E5 optimality gap.")
    parser.add_argument("--output", type=Path, default=Path("results/e5_gap.csv"))
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="CP-SAT seconds per instance.")
    args = parser.parse_args(argv)
    rows = [row for instance in INSTANCES for row in run_instance(instance, args.timeout)]
    write_rows(args.output, rows)
    print(args.output)
    return 0


def run_instance(instance: Instance, timeout_s: float) -> list[dict]:
    grid = random_obstacles(instance.height, instance.width, instance.density, instance.seed)
    start = sample_start(grid, instance.seed)
    bound = lower_bound(grid, start)
    cells = bound + 1
    exact = solve_cover(grid, start, timeout_s) if cells <= MAX_EXACT_CELLS else None
    rows = []
    for name, planner in PLANNERS.items():
        row = {"instance": instance.name, "kind": "exact" if exact else "bound", "cells": cells,
               "start": f"{start[0]}:{start[1]}", "algo": name, "lower_bound": bound}
        if exact is not None:
            row.update(optimal_length=exact.length, optimal=exact.optimal,
                       solver_status=exact.status, solve_time_s=round(exact.solve_time_s, 3))
        row.update(_measure(planner, grid, start, instance.seed, cells, exact))
        rows.append(row)
    return rows


def _measure(planner, grid, start, seed: int, cells: int, exact) -> dict:
    try:
        path = planner(grid, start, seed)
    except Exception as exc:  # one failing planner must not stop the batch
        return {"error": f"{type(exc).__name__}: {exc}"}
    metrics = evaluate(grid, start, path)
    out = {"valid": metrics["valid"]}
    if not metrics["valid"]:
        return out
    length = metrics["length"]
    covered = int(round(metrics["coverage"] * cells))
    out.update(coverage=metrics["coverage"], length=length, covered_cells=covered)
    if cells > 1 and metrics["coverage"] == 1.0:
        out["gap_to_bound"] = (length - (cells - 1)) / (cells - 1)
    if covered > 1:
        out["gap_to_covered_bound"] = (length - (covered - 1)) / (covered - 1)
    if exact is not None and exact.optimal and metrics["coverage"] == 1.0:
        out["gap"] = optimality_gap(length, exact.length)
    return out


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, restval="")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(value) for key, value in row.items()})


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


if __name__ == "__main__":
    raise SystemExit(main())
