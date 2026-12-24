"""E3 — Measure coverage lost by STC due to downsampling, obstacle density, and grid misalignment.

Run from the repository root with::

    python experiments/e3_stc_loss.py
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.algos import stc
from src.api import Cell
from src.eval import evaluate
from src.grid import component_mask, downsample, random_obstacles, sample_start, start_in_free_coarse
from src.viz import draw_missed

RESOLUTION_FACTORS: tuple[int, ...] = (1, 2, 4, 8)
OBSTACLE_DENSITIES: tuple[float, ...] = (0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25)

CSV_COLUMNS: tuple[str, ...] = (
    "experiment",
    "case",
    "tree",
    "resolution",
    "downsample_factor",
    "density",
    "seed",
    "start",
    "start_in_free_coarse",
    "valid",
    "coverage",
    "reachable_cells",
    "covered_cells",
    "missed_cells_count",
    "length",
    "turns90",
    "turns180",
    "overlap",
    "error",
)

MISSED_COLUMNS: tuple[str, ...] = ("case", "resolution", "seed", "row", "col")


def build_base_obstacle_map(size: int = 128) -> np.ndarray:
    """Build a deterministic structured obstacle map for downsampling resolution sweeps.

    Includes thin walls, doorways, and off-grid pillars so downsampling with
    the conservative ``all()`` rule progressively narrows corridors and creates
    partially blocked 2x2 STC coarse cells.
    """
    if size < 16 or size % 8 != 0:
        raise ValueError(f"size must be a multiple of 8 >= 16, got {size}")
    grid = np.ones((size, size), dtype=bool)
    step = size // 8

    # Interior vertical walls with wide doorways.
    for col in (2 * step + 1, 5 * step - 1):
        grid[:, col : col + 2] = False
        grid[step : 2 * step, col : col + 2] = True
        grid[5 * step : 6 * step, col : col + 2] = True

    # Horizontal divider with openings.
    row_mid = 4 * step - 1
    grid[row_mid : row_mid + 2, :] = False
    grid[row_mid : row_mid + 2, step // 2 : step + step // 2] = True
    grid[row_mid : row_mid + 2, 3 * step : 4 * step] = True
    grid[row_mid : row_mid + 2, 6 * step : 7 * step] = True

    # Scattered small pillars (odd-aligned and thin) across rooms.
    pillar_coords = (
        (step, step),
        (step + 5, 3 * step + 3),
        (2 * step + 3, 6 * step + 5),
        (5 * step + 3, step + 3),
        (6 * step + 1, 3 * step + 5),
        (6 * step + 5, 6 * step + 1),
    )
    for r, c in pillar_coords:
        grid[r : min(r + 3, size), c : min(c + 3, size)] = False

    return grid


def build_aligned_map() -> np.ndarray:
    """16x16 map whose obstacles have even sizes and even (row, col) origins."""
    grid = np.ones((16, 16), dtype=bool)
    grid[2:6, 4:6] = False
    grid[4:6, 10:14] = False
    grid[10:12, 2:6] = False
    grid[10:14, 10:12] = False
    return grid


def build_misaligned_map() -> np.ndarray:
    """Same 16x16 obstacle geometry shifted by (+1, +1) off the 2x2 coarse grid."""
    grid = np.ones((16, 16), dtype=bool)
    grid[3:7, 5:7] = False
    grid[5:7, 11:15] = False
    grid[11:13, 3:7] = False
    grid[11:15, 11:13] = False
    return grid


def find_missed_cells(grid: np.ndarray, start: Cell, path: list[Cell]) -> list[Cell]:
    """Return sorted reachable free cells in ``start``'s component not visited by ``path``."""
    reachable = component_mask(grid, start)
    visited = set(path)
    missed = [
        (int(r), int(c))
        for r, c in zip(*np.nonzero(reachable))
        if (int(r), int(c)) not in visited
    ]
    missed.sort()
    return missed


def _evaluate_one(
    experiment: str,
    case: str,
    grid: np.ndarray,
    seed: int,
    tree: str,
    downsample_factor: int | str = "",
    density: float | str = "",
) -> tuple[dict[str, object], list[Cell] | None, list[Cell] | None]:
    """Run STC on a copy of ``grid``, evaluate on original ``grid``, and collect missed cells.

    Per-run errors are recorded in the ``error`` column with blank metrics so the
    rest of the batch continues.
    """
    start: Cell | None = None
    in_coarse: bool | None = None
    try:
        start = sample_start(grid, seed=seed)
        in_coarse = bool(start_in_free_coarse(grid, start))
        path = stc.plan(grid.copy(), start, seed=seed, tree=tree)
        metrics = evaluate(grid, start, path)
        reachable = component_mask(grid, start)
        reachable_count = int(reachable.sum())
        missed = find_missed_cells(grid, start, path)
        covered_count = reachable_count - len(missed)
    except Exception as exc:
        row: dict[str, object] = {
            "experiment": experiment,
            "case": case,
            "tree": tree,
            "resolution": f"{grid.shape[0]}x{grid.shape[1]}",
            "downsample_factor": downsample_factor,
            "density": density,
            "seed": seed,
            "start": "" if start is None else f"{start[0]},{start[1]}",
            "start_in_free_coarse": "" if in_coarse is None else str(in_coarse).lower(),
            "valid": "",
            "coverage": "",
            "reachable_cells": "",
            "covered_cells": "",
            "missed_cells_count": "",
            "length": "",
            "turns90": "",
            "turns180": "",
            "overlap": "",
            "error": f"{type(exc).__name__}: {exc}",
        }
        return row, None, None

    is_valid = bool(metrics["valid"])
    row = {
        "experiment": experiment,
        "case": case,
        "tree": tree,
        "resolution": f"{grid.shape[0]}x{grid.shape[1]}",
        "downsample_factor": downsample_factor,
        "density": density,
        "seed": seed,
        "start": f"{start[0]},{start[1]}",
        "start_in_free_coarse": str(in_coarse).lower(),
        "valid": str(is_valid).lower(),
        "coverage": "" if metrics["coverage"] is None else f"{metrics['coverage']:.6f}",
        "reachable_cells": reachable_count,
        "covered_cells": covered_count,
        "missed_cells_count": len(missed),
        "length": metrics["length"],
        "turns90": metrics["turns90"],
        "turns180": metrics["turns180"],
        "overlap": "" if metrics["overlap"] is None else f"{metrics['overlap']:.6f}",
        "error": "",
    }
    return row, path, missed


def _draw_loss_curves(rows: list[dict[str, object]], out_path: Path) -> None:
    """Plot STC coverage vs downsampling resolution and vs obstacle density."""
    res_groups: dict[int, list[float]] = {}
    res_labels: dict[int, str] = {}
    den_groups: dict[float, list[float]] = {}

    for row in rows:
        if row["valid"] != "true" or row["coverage"] == "":
            continue
        cov = float(row["coverage"])
        if row["experiment"] == "resolution":
            factor = int(row["downsample_factor"])
            res_groups.setdefault(factor, []).append(cov)
            res_labels[factor] = f"{row['resolution']}\n(f={factor})"
        elif row["experiment"] == "density":
            density = float(row["density"])
            den_groups.setdefault(density, []).append(cov)

    figure, (ax_res, ax_den) = plt.subplots(1, 2, figsize=(11, 4.2))
    try:
        factors = sorted(res_groups)
        if factors:
            res_means = [float(np.mean(res_groups[f])) * 100.0 for f in factors]
            res_mins = [float(np.min(res_groups[f])) * 100.0 for f in factors]
            res_maxs = [float(np.max(res_groups[f])) * 100.0 for f in factors]
            x_res = np.arange(len(factors))
            ax_res.plot(x_res, res_means, marker="o", color="#1769aa", linewidth=2)
            ax_res.fill_between(x_res, res_mins, res_maxs, color="#1769aa", alpha=0.18)
            ax_res.set_xticks(x_res)
            ax_res.set_xticklabels([res_labels[f] for f in factors])
        ax_res.set_ylim(0, 105)
        ax_res.set_ylabel("Coverage (%)")
        ax_res.set_title("STC coverage vs. downsampling resolution")
        ax_res.grid(True, linestyle="--", alpha=0.4)

        densities = sorted(den_groups)
        if densities:
            den_means = [float(np.mean(den_groups[d])) * 100.0 for d in densities]
            den_mins = [float(np.min(den_groups[d])) * 100.0 for d in densities]
            den_maxs = [float(np.max(den_groups[d])) * 100.0 for d in densities]
            ax_den.plot([d * 100.0 for d in densities], den_means, marker="s", color="#d84315", linewidth=2)
            ax_den.fill_between([d * 100.0 for d in densities], den_mins, den_maxs, color="#d84315", alpha=0.18)
        ax_den.set_xlabel("Obstacle density (%)")
        ax_den.set_ylim(0, 105)
        den_resolutions = [str(row["resolution"]) for row in rows if row["experiment"] == "density"]
        den_suffix = f" ({den_resolutions[0]})" if den_resolutions else ""
        ax_den.set_title(f"STC coverage vs. obstacle density{den_suffix}")
        ax_den.grid(True, linestyle="--", alpha=0.4)

        figure.tight_layout()
        figure.savefig(out_path, bbox_inches="tight", dpi=150)
    finally:
        plt.close(figure)


def run_e3(
    output_dir: Path,
    seeds: list[int] | None = None,
    tree: str = "dfs",
    base_size: int = 128,
    density_size: int = 64,
) -> dict[str, Path]:
    """Run all E3 STC coverage-loss experiments and write CSVs and figures."""
    run_seeds = [0, 1, 2, 3, 4] if seeds is None else list(seeds)
    if not run_seeds:
        raise ValueError("seeds must not be empty")
    if tree not in stc.VALID_TREES:
        raise ValueError(f"Unknown tree strategy {tree!r}; expected one of {sorted(stc.VALID_TREES)}")

    output_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    missed_rows: list[dict[str, object]] = []

    def _record_missed(row: dict[str, object], missed: list[Cell] | None) -> None:
        if row["valid"] != "true" or missed is None:
            return
        for r, c in missed:
            missed_rows.append(
                {
                    "case": row["case"],
                    "resolution": row["resolution"],
                    "seed": row["seed"],
                    "row": r,
                    "col": c,
                }
            )

    # 1. Coverage vs downsampling resolution
    base_map = build_base_obstacle_map(size=base_size)
    for factor in RESOLUTION_FACTORS:
        grid = base_map if factor == 1 else downsample(base_map, factor)
        for seed in run_seeds:
            row, _path, missed = _evaluate_one(
                experiment="resolution",
                case=f"downsample_f{factor}",
                grid=grid,
                seed=seed,
                tree=tree,
                downsample_factor=factor,
            )
            rows.append(row)
            _record_missed(row, missed)

    # 2. Coverage vs obstacle density
    for density in OBSTACLE_DENSITIES:
        for seed in run_seeds:
            grid = random_obstacles(density_size, density_size, density=density, seed=seed)
            row, _path, missed = _evaluate_one(
                experiment="density",
                case=f"density_{density:.2f}",
                grid=grid,
                seed=seed,
                tree=tree,
                density=f"{density:.2f}",
            )
            rows.append(row)
            _record_missed(row, missed)

    # 3. Grid-aligned vs misaligned 16x16 maps (same obstacles shifted by (+1, +1))
    aligned_grid = build_aligned_map()
    misaligned_grid = build_misaligned_map()

    aligned_sample: tuple[list[Cell], list[Cell], float] | None = None
    misaligned_sample: tuple[list[Cell], list[Cell], float] | None = None

    for case_name, grid in (("aligned", aligned_grid), ("misaligned", misaligned_grid)):
        for seed in run_seeds:
            row, path, missed = _evaluate_one(
                experiment="alignment",
                case=case_name,
                grid=grid,
                seed=seed,
                tree=tree,
            )
            rows.append(row)
            _record_missed(row, missed)
            if row["valid"] == "true" and path is not None and missed is not None and row["coverage"] != "":
                cov_val = float(row["coverage"])
                if case_name == "aligned" and aligned_sample is None:
                    aligned_sample = (path, missed, cov_val)
                elif case_name == "misaligned" and misaligned_sample is None:
                    misaligned_sample = (path, missed, cov_val)

    runs_csv = output_dir / "e3_stc_loss.csv"
    with runs_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    missed_csv = output_dir / "e3_stc_missed_cells.csv"
    with missed_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MISSED_COLUMNS)
        writer.writeheader()
        writer.writerows(missed_rows)

    outputs: dict[str, Path] = {
        "runs_csv": runs_csv,
        "missed_csv": missed_csv,
    }

    if aligned_sample is not None:
        aligned_path, aligned_missed, aligned_cov = aligned_sample
        aligned_png = output_dir / "e3_stc_aligned.png"
        draw_missed(
            aligned_grid,
            aligned_path,
            aligned_missed,
            aligned_png,
            title=f"STC aligned 16x16 (coverage={aligned_cov * 100:.1f}%, missed={len(aligned_missed)})",
            show_coarse_grid=True,
        )
        outputs["aligned_png"] = aligned_png

    if misaligned_sample is not None:
        misaligned_path, misaligned_missed, misaligned_cov = misaligned_sample
        misaligned_png = output_dir / "e3_stc_misaligned.png"
        draw_missed(
            misaligned_grid,
            misaligned_path,
            misaligned_missed,
            misaligned_png,
            title=f"STC misaligned 16x16 (coverage={misaligned_cov * 100:.1f}%, missed={len(misaligned_missed)})",
            show_coarse_grid=True,
        )
        outputs["misaligned_png"] = misaligned_png

    curves_png = output_dir / "e3_stc_loss_curves.png"
    _draw_loss_curves(rows, curves_png)
    outputs["curves_png"] = curves_png

    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="directory for E3 CSV and PNG outputs",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
        help="seeds to run for each configuration",
    )
    parser.add_argument(
        "--tree",
        type=str,
        default="dfs",
        choices=sorted(stc.VALID_TREES),
        help="STC spanning-tree strategy",
    )
    args = parser.parse_args()

    outputs = run_e3(output_dir=args.output_dir, seeds=args.seeds, tree=args.tree)
    print("E3 STC coverage loss outputs:")
    for key, path in outputs.items():
        print(f"  {key}: {path}")


if __name__ == "__main__":
    main()
