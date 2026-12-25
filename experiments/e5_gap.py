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
from scipy import stats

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


SWEEP_SIDES = (6, 8, 10)
SWEEP_DENSITIES = (0.1, 0.2)
SWEEP_SEEDS = (3001, 3002, 3003, 3004, 3005)
SWEEP = tuple(Instance(f"sweep-{side}x{side}-d{int(density * 100)}-s{seed}", side, side, density, seed)
              for side in SWEEP_SIDES for density in SWEEP_DENSITIES for seed in SWEEP_SEEDS)

INSTANCES = SWEEP + (
    Instance("empty-4x4", 4, 4, 0.0, 0),
    Instance("empty-6x6", 6, 6, 0.0, 0),
    Instance("empty-8x8", 8, 8, 0.0, 0),
    Instance("obstacles-8x8-s1", 8, 8, 0.15, 1),
    Instance("obstacles-8x8-s2", 8, 8, 0.15, 2),
    Instance("obstacles-10x10-s3", 10, 10, 0.15, 3),
    Instance("large-32x32-s1", 32, 32, 0.1, 1),
)

SUMMARY_COLUMNS = ("algo", "n_exact", "n_complete", "median_gap", "q25_gap", "q75_gap")
COMPARISON_COLUMNS = ("algo_a", "algo_b", "n_pairs", "median_a", "median_b", "statistic", "p_value", "p_holm")
COMPARISONS = (("wavefront_B", "greedy_nearest"), ("wavefront_B", "bastar"), ("greedy_nearest", "bastar"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E5 optimality gap.")
    parser.add_argument("--output", type=Path, default=Path("results/e5_gap.csv"))
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S, help="CP-SAT seconds per instance.")
    args = parser.parse_args(argv)
    rows = [row for instance in INSTANCES for row in run_instance(instance, args.timeout)]
    write_rows(args.output, rows)
    summary_path = args.output.with_name(args.output.stem + "_summary.csv")
    write_table(summary_path, SUMMARY_COLUMNS, summarize(rows))
    compare_path = args.output.with_name(args.output.stem + "_compare.csv")
    write_table(compare_path, COMPARISON_COLUMNS, compare(rows))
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
        path = planner(grid.copy(), start, seed)
        metrics = evaluate(grid, start, path)
    except Exception as exc:  # one failing planner must not stop the batch
        return {"error": f"{type(exc).__name__}: {exc}"}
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


def _gaps(rows: list[dict]) -> dict[str, dict[str, float]]:
    """``{algo: {instance: gap}}`` for exactly solved instances where the planner covered everything."""
    gaps: dict[str, dict[str, float]] = {}
    for row in rows:
        if row.get("gap") is not None:
            gaps.setdefault(row["algo"], {})[row["instance"]] = float(row["gap"])
    return gaps


def summarize(rows: list[dict]) -> list[dict]:
    """Median and IQR of the gap per planner over the instances it fully covered."""
    exact = {row["instance"] for row in rows if row.get("optimal") is True}
    gaps = _gaps(rows)
    out = []
    for algo in PLANNERS:
        values = list(gaps.get(algo, {}).values())
        row = {"algo": algo, "n_exact": len(exact), "n_complete": len(values)}
        if values:
            q25, mid, q75 = np.percentile(values, [25, 50, 75])
            row.update(median_gap=float(mid), q25_gap=float(q25), q75_gap=float(q75))
        out.append(row)
    return out


def compare(rows: list[dict]) -> list[dict]:
    """Paired Wilcoxon on the gap, only over instances both planners covered; Holm over the table."""
    gaps = _gaps(rows)
    out = []
    for a, b in COMPARISONS:
        shared = sorted(set(gaps.get(a, {})) & set(gaps.get(b, {})))
        left = [gaps[a][name] for name in shared]
        right = [gaps[b][name] for name in shared]
        row = {"algo_a": a, "algo_b": b, "n_pairs": len(shared)}
        if shared:
            row.update(median_a=float(np.median(left)), median_b=float(np.median(right)))
        if any(x != y for x, y in zip(left, right)):
            outcome = stats.wilcoxon(left, right, zero_method="wilcox")
            row.update(statistic=float(outcome.statistic), p_value=float(outcome.pvalue))
        out.append(row)
    for row, adjusted in zip(out, holm([row.get("p_value") for row in out])):
        row["p_holm"] = adjusted
    return out


def holm(p_values: list) -> list:
    """Holm step-down adjustment. ``None`` entries stay ``None`` and are not counted."""
    indexed = sorted((p, i) for i, p in enumerate(p_values) if p is not None)
    adjusted = [None] * len(p_values)
    running = 0.0
    for rank, (p, index) in enumerate(indexed):
        running = max(running, min(1.0, (len(indexed) - rank) * p))
        adjusted[index] = running
    return adjusted


def write_rows(path: Path, rows: list[dict]) -> None:
    write_table(path, COLUMNS, rows)


def write_table(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, restval="")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(value) for key, value in row.items()})


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, float):
        return format(value, ".17g")
    return str(value)


if __name__ == "__main__":
    raise SystemExit(main())
