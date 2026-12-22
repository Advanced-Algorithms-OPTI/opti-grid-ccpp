"""Chạy ablation BA* theo từng yếu tố, dùng chung các instance đã cấu hình."""

import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.algos.bastar import plan_with_stats
from src.eval import evaluate
from src.stats import write_tables


VARIANTS = (
    ("default", "none", "paper", "euclidean", "manhattan"),
    ("movement_order", "right_before_left", "right_before_left", "euclidean", "manhattan"),
    ("backtracking_selection", "astar_path_length", "paper", "astar_path_length", "manhattan"),
    ("astar_heuristic", "zero", "paper", "euclidean", "zero"),
)
PAIRED_FACTORS = ("movement_order", "backtracking_selection", "astar_heuristic")
PAIRED_METRICS = (
    "coverage", "length", "turns90", "turns180", "overlap",
    "runtime_seconds", "astar_calls", "astar_expanded",
)


def build_grid(instance: dict) -> np.ndarray:
    height, width = instance["height"], instance["width"]
    kind = instance["kind"]
    if kind == "room":
        return np.ones((height, width), dtype=bool)
    if kind == "comb":
        grid = np.zeros((height, width), dtype=bool)
        row = height // 2
        grid[row, :] = True
        for col in range(1, width - 1, 2):
            grid[: row + 1, col] = True
        return grid
    if kind == "spiral":
        grid = np.zeros((height, width), dtype=bool)
        segments = (
            [(1, col) for col in range(1, width - 1)],
            [(row, width - 2) for row in range(2, height - 1)],
            [(height - 2, col) for col in range(width - 3, 2, -1)],
            [(row, 3) for row in range(height - 3, 2, -1)],
            [(3, col) for col in range(4, width - 3)],
            [(row, width - 4) for row in range(4, height - 4)],
        )
        for segment in segments:
            for cell in segment:
                grid[cell] = True
        return grid
    raise ValueError(f"Loại bản đồ không được hỗ trợ: {kind}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/e4c_bastar.json",
        help="tệp JSON cấu hình instance và seed",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/e4c_bastar.csv",
        help="đường dẫn CSV kết quả",
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    rows: list[dict] = []
    fieldnames = (
        "instance_id", "seed", "variant", "changed_factor", "changed_setting",
        "movement_order", "backtracking_selection", "astar_heuristic", "free_cells",
        "valid", "coverage", "length", "turns90", "turns180", "overlap",
        "runtime_seconds", "astar_calls", "astar_expanded", "error",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as csv_file:
        csv.DictWriter(csv_file, fieldnames=fieldnames).writeheader()

    for instance in config["instances"]:
        grid = build_grid(instance)
        start = tuple(instance["start"])
        for variant, setting, movement_order, selection, heuristic in VARIANTS:
            row = {
                "instance_id": instance["id"],
                "seed": config["seed"],
                "variant": variant,
                "changed_factor": variant,
                "changed_setting": setting,
                "movement_order": movement_order,
                "backtracking_selection": selection,
                "astar_heuristic": heuristic,
                "free_cells": int(grid.sum()),
                "valid": "",
                "coverage": "",
                "length": "",
                "turns90": "",
                "turns180": "",
                "overlap": "",
                "runtime_seconds": "",
                "astar_calls": "",
                "astar_expanded": "",
                "error": "",
            }
            try:
                plan_grid = grid.copy()
                started = perf_counter()
                path, stats = plan_with_stats(
                    plan_grid,
                    start,
                    seed=config["seed"],
                    movement_order=movement_order,
                    backtracking_selection=selection,
                    astar_heuristic=heuristic,
                )
                row["runtime_seconds"] = perf_counter() - started
                metrics = evaluate(grid, start, path)
                row.update(
                    {
                        "valid": metrics["valid"],
                        "coverage": metrics["coverage"],
                        "length": metrics["length"],
                        "turns90": metrics["turns90"],
                        "turns180": metrics["turns180"],
                        "overlap": metrics["overlap"],
                        "astar_calls": stats.astar_calls,
                        "astar_expanded": stats.astar_expanded,
                    }
                )
                if not metrics["valid"]:
                    row["error"] = "invalid_path"
                elif metrics["coverage"] != 1:
                    row["error"] = "coverage_incomplete"
            except Exception as error:
                row["error"] = f"{type(error).__name__}: {error}"
            rows.append(row)
            with args.output.open("a", newline="", encoding="utf-8") as csv_file:
                csv.DictWriter(csv_file, fieldnames=fieldnames).writerow(row)

    # Schema ghép cặp của T33: mỗi yếu tố có baseline và một ablation trên
    # cùng instance/seed; baseline được lặp riêng cho từng yếu tố.
    by_instance_variant = {
        (row["instance_id"], row["variant"]): row for row in rows
    }
    paired_rows: list[dict] = []
    for instance in config["instances"]:
        instance_id = instance["id"]
        baseline = by_instance_variant[(instance_id, "default")]
        for factor in PAIRED_FACTORS:
            alternate = by_instance_variant[(instance_id, factor)]
            for label, source in (("default", baseline), ("ablation", alternate)):
                paired_rows.append(
                    {
                        "instance_id": instance_id,
                        "seed": config["seed"],
                        "factor": factor,
                        "setting": source["changed_setting"],
                        "algo": label,
                        **{metric: source[metric] for metric in PAIRED_METRICS},
                        "valid": source["valid"],
                        "error": source["error"],
                    }
                )

    paired_output = args.output.with_name("e4c_bastar_paired.csv")
    with paired_output.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=paired_rows[0].keys())
        writer.writeheader()
        writer.writerows(paired_rows)
    table_paths = write_tables(
        paired_output,
        args.output.parent / "e4c_bastar_tables",
        metrics=PAIRED_METRICS,
        group_cols=("factor",),
        instance_cols=("instance_id", "seed"),
        holm_scope="per_metric",
    )
    print(
        f"Đã ghi {len(rows)} dòng E4c, {len(paired_rows)} dòng ghép cặp "
        f"và bảng T33 tại {args.output.parent / 'e4c_bastar_tables'}"
    )


if __name__ == "__main__":
    main()
