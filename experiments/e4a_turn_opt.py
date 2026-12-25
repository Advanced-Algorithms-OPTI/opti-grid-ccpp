"""T45 — Evaluate turn-minimizing STC local search against E4a baseline on identical instances.

Compares ``src.ext.turn_opt.plan`` against the E4a baseline spanning-tree
strategy (default: ``dfs_straight``, the lowest-turn strategy from E4a) on the
same 30 seeds and obstacle-density slices as ``experiments/e4a_tree.py``.
Computes median/IQR and paired Wilcoxon + Holm statistics via the T33
``src.stats`` pipeline, and writes a percentage turn-reduction table.

Run from the repository root with::

    python experiments/e4a_turn_opt.py --baseline dfs_straight --method hill_climbing --budget 200
"""

from __future__ import annotations

import argparse
import csv
import platform
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.e4a_tree import (
    DEFAULT_DENSITIES,
    DEFAULT_SEEDS,
    DEFAULT_SIDE,
    PRIMARY_METRICS,
    RUN_COLUMNS,
    density_family,
)
from src.algos import stc
from src.api import SearchCounters
from src.eval import evaluate
from src.ext import turn_opt
from src.grid import random_obstacles, sample_start, start_in_free_coarse
from src.runner.run import _library_versions
from src.stats import write_tables

REDUCTION_COLUMNS: tuple[str, ...] = (
    "family",
    "resolution",
    "baseline",
    "method",
    "budget",
    "n_paired",
    "baseline_median_turns",
    "opt_median_turns",
    "median_reduction_abs",
    "median_reduction_pct",
    "p_value",
    "p_holm",
    "significant",
    "rank_biserial",
)


def _format_float(value: float | None, *, fixed_6: bool = False) -> str:
    if value is None:
        return ""
    if fixed_6:
        return f"{value:.6f}"
    return format(value, ".10g")


def _build_reduction_rows(
    runs_csv: Path,
    pairwise_csv: Path,
    *,
    baseline_algo: str,
    opt_algo: str,
    baseline_tree: str,
    method: str,
    budget: int,
) -> list[dict[str, str]]:
    """Compute per-density percentage turn reduction from runs CSV and T33 pairwise CSV."""
    by_group: dict[tuple[str, str], dict[str, dict[str, float]]] = {}
    with runs_csv.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["valid"] != "true" or row["turns"] == "":
                continue
            gkey = (row["family"], row["resolution"])
            by_group.setdefault(gkey, {}).setdefault(row["seed"], {})[row["algo"]] = float(row["turns"])

    pw_lookup: dict[tuple[str, str], dict[str, str]] = {}
    with pairwise_csv.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["metric"] != "turns":
                continue
            pw_lookup[(row["family"], row["resolution"])] = row

    reduction_rows: list[dict[str, str]] = []
    for (family, resolution), seed_map in by_group.items():
        base_vals: list[float] = []
        opt_vals: list[float] = []
        abs_diffs: list[float] = []
        pct_diffs: list[float] = []
        for algo_vals in seed_map.values():
            if baseline_algo in algo_vals and opt_algo in algo_vals:
                b = algo_vals[baseline_algo]
                o = algo_vals[opt_algo]
                base_vals.append(b)
                opt_vals.append(o)
                abs_diffs.append(b - o)
                if b > 0:
                    pct_diffs.append(100.0 * (b - o) / b)

        pw = pw_lookup.get((family, resolution), {})
        reduction_rows.append(
            {
                "family": family,
                "resolution": resolution,
                "baseline": baseline_tree,
                "method": method,
                "budget": str(budget),
                "n_paired": str(len(base_vals)),
                "baseline_median_turns": _format_float(float(np.median(base_vals))) if base_vals else "",
                "opt_median_turns": _format_float(float(np.median(opt_vals))) if opt_vals else "",
                "median_reduction_abs": _format_float(float(np.median(abs_diffs))) if abs_diffs else "",
                "median_reduction_pct": f"{float(np.median(pct_diffs)):.2f}" if pct_diffs else "",
                "p_value": pw.get("p_value", ""),
                "p_holm": pw.get("p_holm", ""),
                "significant": pw.get("significant", ""),
                "rank_biserial": pw.get("rank_biserial", ""),
            }
        )
    return reduction_rows


def _reduction_to_markdown(rows: list[dict[str, str]]) -> str:
    headers = list(REDUCTION_COLUMNS)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row.get(col, "") or "—" for col in headers) + " |")
    return "\n".join(lines) + "\n"


def run_turn_opt(
    output_dir: Path,
    *,
    baseline_tree: str = turn_opt.DEFAULT_BASELINE_TREE,
    method: str = turn_opt.DEFAULT_METHOD,
    budget: int = turn_opt.DEFAULT_BUDGET,
    seeds: list[int] | tuple[int, ...] = DEFAULT_SEEDS,
    densities: list[float] | tuple[float, ...] = DEFAULT_DENSITIES,
    side: int = DEFAULT_SIDE,
    alpha: float = 0.05,
    holm_scope: str = "per_config_metric",
) -> dict[str, Path]:
    """Run baseline vs. turn_opt on E4a instances and write CSV/Markdown tables."""
    if baseline_tree not in stc.VALID_TREES:
        raise ValueError(f"Unknown baseline_tree {baseline_tree!r}")
    if method not in turn_opt.VALID_METHODS:
        raise ValueError(f"Unknown method {method!r}")
    if not seeds:
        raise ValueError("seeds must not be empty")
    if not densities:
        raise ValueError("densities must not be empty")
    if side < 2:
        raise ValueError(f"side must be >= 2, got {side}")
    for density in densities:
        if not 0.0 <= density < 1.0:
            raise ValueError(f"density must be in [0, 1), got {density}")

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    py_ver = platform.python_version()
    libs = _library_versions()
    plat = platform.platform()

    baseline_algo = f"stc_{baseline_tree}"
    opt_algo = f"stc_turn_opt_{method}"
    planners = (
        (
            baseline_algo,
            lambda g, s, sd, c: stc.plan(g, s, seed=sd, tree=baseline_tree, counters=c),
        ),
        (
            opt_algo,
            lambda g, s, sd, c: turn_opt.plan(
                g,
                s,
                seed=sd,
                baseline_tree=baseline_tree,
                method=method,
                budget=budget,
                counters=c,
            ),
        ),
    )

    rows: list[dict[str, str]] = []
    for density in densities:
        family = density_family(density, side)
        instances = []
        for seed in seeds:
            seed_int = int(seed)
            try:
                grid = random_obstacles(side, side, density=density, seed=seed_int)
                start = sample_start(grid, seed=seed_int)
                in_coarse: bool | None = bool(start_in_free_coarse(grid, start))
                instance_error = ""
            except Exception as exc:
                grid = None
                start = None
                in_coarse = None
                instance_error = f"{type(exc).__name__}: {exc}"
            instances.append((seed_int, grid, start, in_coarse, instance_error))

        for algo_name, runner_fn in planners:
            for seed, grid, start, in_coarse, instance_error in instances:
                counters = SearchCounters()
                runtime_s: float | None = None
                error = instance_error
                metrics: dict | None = None
                if not instance_error and grid is not None and start is not None:
                    try:
                        plan_grid = grid.copy()
                        started = time.perf_counter()
                        try:
                            path = runner_fn(plan_grid, start, seed, counters)
                        finally:
                            runtime_s = time.perf_counter() - started
                        metrics = evaluate(grid, start, path)
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"

                if metrics is None:
                    valid_str = cov_str = len_str = turns_str = t90_str = t180_str = ov_str = ""
                else:
                    t90 = int(metrics["turns90"])
                    t180 = int(metrics["turns180"])
                    valid_str = "true" if metrics["valid"] else "false"
                    cov_str = _format_float(metrics["coverage"])
                    len_str = str(metrics["length"])
                    turns_str = str(t90 + t180)
                    t90_str = str(t90)
                    t180_str = str(t180)
                    ov_str = _format_float(metrics["overlap"])

                rows.append(
                    {
                        "algo": algo_name,
                        "family": family,
                        "resolution": str(side),
                        "seed": str(seed),
                        "start": "" if start is None else f"{start[0]},{start[1]}",
                        "start_in_free_coarse": ""
                        if in_coarse is None
                        else ("true" if in_coarse else "false"),
                        "valid": valid_str,
                        "coverage": cov_str,
                        "length": len_str,
                        "turns": turns_str,
                        "turns90": t90_str,
                        "turns180": t180_str,
                        "overlap": ov_str,
                        "runtime_s": _format_float(runtime_s, fixed_6=True),
                        "nodes": "" if counters.nodes is None else str(counters.nodes),
                        "backtracks": "" if counters.backtracks is None else str(counters.backtracks),
                        "astar_calls": "" if counters.astar_calls is None else str(counters.astar_calls),
                        "peak_memory_bytes": "",
                        "timeout": "false",
                        "error": error,
                        "python": py_ver,
                        "libraries": libs,
                        "platform": plat,
                    }
                )

    runs_csv = out_dir / "t45_turn_opt_runs.csv"
    with runs_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RUN_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    written = write_tables(
        runs_csv,
        out_dir,
        metrics=PRIMARY_METRICS,
        fmt="both",
        alpha=alpha,
        holm_scope=holm_scope,
        prefix="t45_turn_opt_",
    )

    reduction_rows = _build_reduction_rows(
        runs_csv,
        written["pairwise_csv"],
        baseline_algo=baseline_algo,
        opt_algo=opt_algo,
        baseline_tree=baseline_tree,
        method=method,
        budget=budget,
    )
    reduction_csv = out_dir / "t45_turn_opt_reduction.csv"
    with reduction_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=REDUCTION_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(reduction_rows)

    reduction_md = out_dir / "t45_turn_opt_reduction.md"
    reduction_md.write_text(_reduction_to_markdown(reduction_rows), encoding="utf-8")

    return {
        "runs_csv": runs_csv,
        **written,
        "reduction_csv": reduction_csv,
        "reduction_md": reduction_md,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="directory for T45 CSV and Markdown outputs (default: results)",
    )
    parser.add_argument(
        "--baseline",
        type=str,
        default=turn_opt.DEFAULT_BASELINE_TREE,
        choices=sorted(stc.VALID_TREES),
        help="E4a baseline spanning-tree strategy (default: dfs_straight)",
    )
    parser.add_argument(
        "--method",
        type=str,
        default=turn_opt.DEFAULT_METHOD,
        choices=sorted(turn_opt.VALID_METHODS),
        help="local-search method (default: hill_climbing)",
    )
    parser.add_argument(
        "--budget",
        type=int,
        default=turn_opt.DEFAULT_BUDGET,
        help="evaluation budget per instance (default: 200)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="seeds to run (default: 0..29, matching E4a)",
    )
    parser.add_argument(
        "--densities",
        type=float,
        nargs="+",
        default=list(DEFAULT_DENSITIES),
        help="obstacle densities (default: 0.0 0.02 0.05 0.10, matching E4a)",
    )
    parser.add_argument(
        "--side",
        type=int,
        default=DEFAULT_SIDE,
        help="square grid side length (default: 32, matching E4a)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="significance level for Holm-adjusted p-values (default: 0.05)",
    )
    args = parser.parse_args(argv)

    outputs = run_turn_opt(
        args.output_dir,
        baseline_tree=args.baseline,
        method=args.method,
        budget=args.budget,
        seeds=args.seeds,
        densities=args.densities,
        side=args.side,
        alpha=args.alpha,
    )
    print("T45 turn-minimizing STC outputs:")
    for key, path in outputs.items():
        print(f"  {key}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
