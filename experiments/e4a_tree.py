"""E4a — Ablation of the four STC spanning-tree strategies across 30 seeds and obstacle densities.

Runs ``dfs``, ``bfs``, ``prim_random``, and ``dfs_straight`` on identical
``(grid, start, seed)`` instances, logs official evaluator metrics to CSV, and
generates median/IQR and paired Wilcoxon + Holm tables through the T33
``src.stats`` pipeline.

Run from the repository root with::

    python experiments/e4a_tree.py
"""

from __future__ import annotations

import argparse
import csv
import platform
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.algos import stc
from src.api import SearchCounters
from src.eval import evaluate
from src.grid import random_obstacles, sample_start, start_in_free_coarse
from src.runner.run import _library_versions
from src.stats import write_tables

STRATEGIES: tuple[str, ...] = ("dfs", "bfs", "prim_random", "dfs_straight")
DEFAULT_SEEDS: tuple[int, ...] = tuple(range(30))
DEFAULT_DENSITIES: tuple[float, ...] = (0.0, 0.02, 0.05, 0.10)
DEFAULT_SIDE: int = 32
PRIMARY_METRICS: tuple[str, ...] = ("turns", "coverage")

RUN_COLUMNS: tuple[str, ...] = (
    "algo",
    "family",
    "resolution",
    "seed",
    "start",
    "start_in_free_coarse",
    "valid",
    "coverage",
    "length",
    "turns",
    "turns90",
    "turns180",
    "overlap",
    "runtime_s",
    "nodes",
    "backtracks",
    "astar_calls",
    "peak_memory_bytes",
    "timeout",
    "error",
    "python",
    "libraries",
    "platform",
)


def density_family(density: float, side: int) -> str:
    """Encode obstacle density and grid size in ``family`` so groups stay distinct."""
    pct = int(round(density * 100))
    if density != pct / 100:
        return f"random_density{density!r}_{side}"
    return f"random_d{pct:02d}_{side}"


def _format_float(value: float | None, *, fixed_6: bool = False) -> str:
    if value is None:
        return ""
    if fixed_6:
        return f"{value:.6f}"
    return format(value, ".10g")


def run_e4a(
    output_dir: Path,
    *,
    seeds: list[int] | tuple[int, ...] = DEFAULT_SEEDS,
    densities: list[float] | tuple[float, ...] = DEFAULT_DENSITIES,
    side: int = DEFAULT_SIDE,
    alpha: float = 0.05,
    holm_scope: str = "per_config_metric",
) -> dict[str, Path]:
    """Run E4a STC spanning-tree ablation and write raw CSV + T33 stats tables."""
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

    rows: list[dict[str, str]] = []
    for density in densities:
        family = density_family(density, side)
        # Pre-generate identical (grid, start) instances for all 4 strategies.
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

        for strategy in STRATEGIES:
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
                            path = stc.plan(plan_grid, start, seed=seed, tree=strategy, counters=counters)
                        finally:
                            runtime_s = time.perf_counter() - started
                        metrics = evaluate(grid, start, path)
                    except Exception as exc:
                        error = f"{type(exc).__name__}: {exc}"

                if metrics is None:
                    valid_str = ""
                    cov_str = ""
                    len_str = ""
                    turns_str = ""
                    t90_str = ""
                    t180_str = ""
                    ov_str = ""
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
                        "algo": strategy,
                        "family": family,
                        "resolution": str(side),
                        "seed": str(seed),
                        "start": "" if start is None else f"{start[0]},{start[1]}",
                        "start_in_free_coarse": "" if in_coarse is None else ("true" if in_coarse else "false"),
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

    runs_csv = out_dir / "e4a_tree_runs.csv"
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
        prefix="e4a_tree_",
    )
    return {"runs_csv": runs_csv, **written}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="directory for E4a CSV and Markdown tables (default: results)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=list(DEFAULT_SEEDS),
        help="seeds to run (default: 0..29, 30 seeds)",
    )
    parser.add_argument(
        "--densities",
        type=float,
        nargs="+",
        default=list(DEFAULT_DENSITIES),
        help="obstacle densities for slicing (default: 0.0 0.02 0.05 0.10)",
    )
    parser.add_argument(
        "--side",
        type=int,
        default=DEFAULT_SIDE,
        help="square grid side length (default: 32)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="significance level for Holm-adjusted p-values (default: 0.05)",
    )
    args = parser.parse_args(argv)

    outputs = run_e4a(
        args.output_dir,
        seeds=args.seeds,
        densities=args.densities,
        side=args.side,
        alpha=args.alpha,
    )
    print("E4a STC tree ablation outputs:")
    for key, path in outputs.items():
        print(f"  {key}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
