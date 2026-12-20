"""Generate visual outputs for a BA* coverage demonstration.

Run from the repository root with::

    python scripts/demo_bastar.py
"""

import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.algos.bastar import plan_with_stats
from src.eval import evaluate
from src.viz import draw_path, draw_visits, write_animation


def build_demo_grid() -> np.ndarray:
    """Return a connected U-shaped room with a narrow entrance."""
    grid = np.zeros((12, 16), dtype=bool)
    grid[1:11, 1] = True
    grid[10, 1:15] = True
    grid[1:11, 14] = True
    grid[1:4, 7:9] = True
    grid[4, 7:12] = True
    return grid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/bastar_demo"),
        help="directory for generated PNG and GIF files",
    )
    args = parser.parse_args()

    grid = build_demo_grid()
    start = (10, 1)
    path, stats = plan_with_stats(grid, start, seed=0)
    metrics = evaluate(grid, start, path)
    if not metrics["valid"] or metrics["coverage"] != 1:
        raise RuntimeError(f"BA* did not cover the start component: {metrics}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    draw_path(grid, path, args.output_dir / "bastar_path.png")
    draw_visits(grid, path, args.output_dir / "bastar_visits.png")
    write_animation(grid, path, args.output_dir / "bastar_animation.gif")

    print(f"path length: {len(path) - 1}")
    print(f"coverage: {metrics['coverage']}")
    print(f"backtracks: {stats.backtracks}")
    print(f"A* calls: {stats.astar_calls}")
    print(f"outputs: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
