"""Profile the three main phases of STC on an E2-sized open grid using cProfile.

Reproduce the E2 256x256 breakdown from the repository root with::

    python scripts/profile_stc.py --side 256 --tree dfs --seeds 0 1 2 3 4
"""

import argparse
import cProfile
import pstats
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.algos import stc
from src.grid import random_obstacles, sample_start

PHASES: tuple[tuple[str, str], ...] = (
    ("_build_spanning_tree", "Spanning tree build"),
    ("_build_subcell_graph", "Sub-cell cycle graph"),
    ("_trace_open_cycle", "Path trace"),
)


def profile_stc(
    side: int = 256,
    tree: str = "dfs",
    seeds: list[int] | None = None,
    density: float = 0.0,
) -> tuple[pstats.Stats, dict[str, tuple[float, float]]]:
    """Run ``stc.plan`` under ``cProfile`` and return stats plus per-function timings.

    Returns ``(stats, timings)`` where ``timings[func_name] = (tottime_s, cumtime_s)``
    for functions defined in ``src/algos/stc.py``.
    """
    if side < 2:
        raise ValueError(f"side must be >= 2, got {side}")
    if tree not in stc.VALID_TREES:
        raise ValueError(f"Unknown tree strategy {tree!r}; expected one of {sorted(stc.VALID_TREES)}")
    if not 0.0 <= density < 1.0:
        raise ValueError(f"density must be in [0, 1), got {density}")

    run_seeds = [0, 1, 2, 3, 4] if seeds is None else list(seeds)
    if not run_seeds:
        raise ValueError("seeds must not be empty")

    if density == 0.0:
        grid = np.ones((side, side), dtype=bool)
    else:
        grid = random_obstacles(side, side, density=density, seed=run_seeds[0])

    starts = [sample_start(grid, seed=seed) for seed in run_seeds]

    profiler = cProfile.Profile()
    profiler.enable()
    for start, seed in zip(starts, run_seeds):
        stc.plan(grid, start, seed=seed, tree=tree)
    profiler.disable()

    stats = pstats.Stats(profiler)
    stc_file = Path(stc.__file__).resolve()
    timings: dict[str, tuple[float, float]] = {}
    for (filename, _lineno, func_name), (_cc, _nc, tottime, cumtime, _callers) in stats.stats.items():
        if Path(filename).resolve() == stc_file:
            prev_tot, prev_cum = timings.get(func_name, (0.0, 0.0))
            timings[func_name] = (prev_tot + tottime, prev_cum + cumtime)

    return stats, timings


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", type=int, default=256, help="square grid side length (E2 uses 32, 64, 128, 256)")
    parser.add_argument(
        "--tree",
        type=str,
        default="dfs",
        choices=sorted(stc.VALID_TREES),
        help="STC spanning-tree strategy",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
        help="seeds to run (default matches E2: 0 1 2 3 4)",
    )
    parser.add_argument(
        "--density",
        type=float,
        default=0.0,
        help="obstacle density (0.0 = open grid matching E2 e2_open)",
    )
    args = parser.parse_args(argv)

    stats, timings = profile_stc(
        side=args.side,
        tree=args.tree,
        seeds=args.seeds,
        density=args.density,
    )

    n_runs = len(args.seeds)
    if "plan" not in timings or not all(name in timings for name, _ in PHASES):
        print("Incomplete profile. No ranking available.")
        return
    plan_cum = timings["plan"][1]
    ranked = sorted(
        (
            (func_name, label, timings.get(func_name, (0.0, 0.0))[1])
            for func_name, label in PHASES
        ),
        key=lambda item: item[2],
        reverse=True,
    )
    three_phase_cum = sum(cum for _, _, cum in ranked)
    other_cum = max(0.0, plan_cum - three_phase_cum)

    print(
        f"STC cProfile | map={args.side}x{args.side} (N={args.side * args.side}, "
        f"density={args.density}) | tree={args.tree} | runs={n_runs} (seeds={args.seeds})"
    )
    print(f"Total plan cumtime: {plan_cum:.4f}s ({plan_cum / n_runs:.4f}s / run)")
    print()
    print(f"{'Rank':<5} {'Phase':<26} {'Function':<24} {'Cumtime (s)':>12} {'Per run (s)':>12} {'Share (%)':>10}")
    print("-" * 93)
    for rank, (func_name, label, cum) in enumerate(ranked, start=1):
        pct = 100.0 * cum / plan_cum if plan_cum > 0 else 0.0
        print(f"{rank:<5} {label:<26} {func_name:<24} {cum:>12.4f} {cum / n_runs:>12.4f} {pct:>9.1f}%")
    other_pct = 100.0 * other_cum / plan_cum if plan_cum > 0 else 0.0
    print(f"{'-':<5} {'Other (assert, downsample)':<26} {'(remainder)':<24} {other_cum:>12.4f} {other_cum / n_runs:>12.4f} {other_pct:>9.1f}%")
    print()

    ranking_str = " > ".join(func_name for func_name, _, _ in ranked)
    top_func, top_label, top_cum = ranked[0]
    top_pct = 100.0 * top_cum / plan_cum if plan_cum > 0 else 0.0
    print(f"Phase ranking: {ranking_str}")
    print(
        f"Conclusion: {top_label} ({top_func}) takes the largest share "
        f"at {top_pct:.1f}% of plan cumtime ({top_cum / n_runs:.4f}s / {plan_cum / n_runs:.4f}s per run)."
    )
    print()
    print("cProfile breakdown (src/algos/stc.py):")
    stats.sort_stats("cumtime").print_stats(r"algos[\\/]stc\.py")


if __name__ == "__main__":
    main()
