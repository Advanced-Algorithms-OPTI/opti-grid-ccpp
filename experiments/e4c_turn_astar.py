"""Đo ảnh hưởng của phạt quay A* trong BA* trên cùng instance E4c."""

import argparse
import csv
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.e4c_bastar import build_grid
from src.algos.bastar import plan_with_stats
from src.eval import evaluate


TURN_PENALTIES = (0.0, 0.25, 0.5, 1.0, 2.0)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=ROOT / "configs/e4c_bastar.json",
        help="cùng manifest instance nhỏ dùng cho E4c",
    )
    parser.add_argument(
        "--output", type=Path, default=ROOT / "results/e4c_turn_astar.csv",
        help="đường dẫn CSV đầu ra",
    )
    args = parser.parse_args()
    import json

    config = json.loads(args.config.read_text(encoding="utf-8"))
    rows: list[dict] = []
    fieldnames = (
        "instance_id", "seed", "turn_penalty_lambda", "valid", "coverage",
        "length", "turns90", "turns180", "overlap", "runtime_seconds",
        "astar_calls", "astar_expanded", "heuristic_admissible", "optimality_claim", "error",
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as csv_file:
        csv.DictWriter(csv_file, fieldnames=fieldnames).writeheader()

    for instance in config["instances"]:
        grid = build_grid(instance)
        start = tuple(instance["start"])
        for penalty in TURN_PENALTIES:
            row = {
                "instance_id": instance["id"],
                "seed": config["seed"],
                "turn_penalty_lambda": penalty,
                "valid": "",
                "coverage": "",
                "length": "",
                "turns90": "",
                "turns180": "",
                "overlap": "",
                "runtime_seconds": "",
                "astar_calls": "",
                "astar_expanded": "",
                "heuristic_admissible": True,
                "optimality_claim": "",
                "error": "",
            }
            try:
                plan_grid = grid.copy()
                started = perf_counter()
                path, stats = plan_with_stats(
                    plan_grid,
                    start,
                    seed=config["seed"],
                    backtracking_selection="euclidean",
                    astar_heuristic="manhattan",
                    turn_penalty=penalty,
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
                        "optimality_claim": "weighted_objective_optimal",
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
    print(f"Đã ghi {len(rows)} dòng kết quả vào {args.output}")


if __name__ == "__main__":
    main()
