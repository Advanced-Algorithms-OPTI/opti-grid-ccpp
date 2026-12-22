"""Đo thời gian các pha BA* trên bản đồ phòng và bản đồ răng lược.

Chạy lại bằng ``python scripts/profile_bastar.py`` từ thư mục gốc dự án.
"""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.algos.bastar import plan_with_stats
from src.eval import evaluate


def maps() -> list[tuple[str, np.ndarray, tuple[int, int]]]:
    room = np.ones((20, 30), dtype=bool)
    comb = np.zeros((21, 31), dtype=bool)
    comb[10, :] = True
    for col in range(1, 30, 2):
        comb[1:11, col] = True
    return [("Phòng 20x30", room, (0, 0)), ("Răng lược 21x31", comb, (10, 0))]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    print("Bản đồ | Ô trống | Số lần gọi A* | Node A* mở rộng | Quét % | A* % | Cập nhật frontier %")
    print("--- | ---: | ---: | ---: | ---: | ---: | ---:")
    for name, grid, start in maps():
        # Keep the evaluator's reference map immutable if a planner ever
        # mutates its input in place.
        path, stats = plan_with_stats(grid.copy(), start, seed=0)
        metrics = evaluate(grid, start, path)
        if not metrics["valid"] or metrics["coverage"] != 1:
            raise RuntimeError(f"BA* không phủ hợp lệ bản đồ {name}: {metrics}")
        total = stats.boustrophedon_seconds + stats.astar_seconds + stats.frontier_update_seconds
        def pct(value: float) -> float:
            return 100 * value / total if total else 0.0
        print(
            f"{name} | {int(grid.sum())} | {stats.astar_calls} | {stats.astar_expanded} "
            f"| {pct(stats.boustrophedon_seconds):.1f}% | {pct(stats.astar_seconds):.1f}% "
            f"| {pct(stats.frontier_update_seconds):.1f}%"
        )


if __name__ == "__main__":
    main()
