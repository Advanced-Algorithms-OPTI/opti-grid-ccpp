"""Tạo GIF và hình coverage để so sánh STC, Wavefront, BA*.

Chạy từ gốc repo:

    python scripts/demo_algorithm_comparison.py

Đầu ra nằm trong ``results/algorithm_comparison/``. Cả ba planner dùng cùng
lưới 8×10 và start=(0, 0); vật cản tạo các khối 2×2 không hợp lệ cho STC.
"""

from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.algos.bastar import plan as bastar_plan
from src.algos.stc import plan as stc_plan
from src.algos.wavefront import plan as wavefront_plan
from src.eval import evaluate
from src.viz import draw_coverage_curves, draw_missed, write_comparison_animation
from src.viz import write_animation


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    output = ROOT / "results" / "algorithm_comparison"
    output.mkdir(parents=True, exist_ok=True)

    # Fixed map selected so the three valid paths have visibly different
    # lengths/coverage curves while STC leaves reachable cells uncovered.
    grid = np.array(
        [
            [1, 1, 1, 0, 1, 1, 1, 0, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 1, 0, 0, 1, 0, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=bool,
    )
    start = (0, 0)
    paths = {
        "STC": stc_plan(grid.copy(), start, seed=0),
        "Wavefront": wavefront_plan(grid.copy(), start, seed=0),
        "BA*": bastar_plan(grid.copy(), start, seed=0),
    }
    metrics = {name: evaluate(grid, start, path) for name, path in paths.items()}
    for name, result in metrics.items():
        if not result["valid"]:
            raise RuntimeError(f"{name}: đường đi không hợp lệ: {result}")

    write_comparison_animation(
        grid, paths, output / "stc_wavefront_bastar.gif"
    )
    for name, path in paths.items():
        safe_name = name.lower().replace("*", "astar")
        write_animation(grid, path, output / f"{safe_name}.gif")
    draw_coverage_curves(grid, paths, output / "coverage_by_steps.png")

    reachable = set()
    pending = [start]
    while pending:
        cell = pending.pop()
        if cell in reachable:
            continue
        row, col = cell
        if not (0 <= row < grid.shape[0] and 0 <= col < grid.shape[1]) or not grid[cell]:
            continue
        reachable.add(cell)
        pending.extend(((row - 1, col), (row, col + 1), (row + 1, col), (row, col - 1)))
    stc_missed = sorted(reachable - set(paths["STC"]))
    if not stc_missed:
        raise RuntimeError("Bản đồ demo không tạo ô STC bị sót như dự kiến")
    draw_missed(
        grid,
        paths["STC"],
        stc_missed,
        output / "stc_missed_cells.png",
        title="STC: các ô tự do tới được nhưng chưa phủ",
        show_coarse_grid=True,
    )

    print("Planner | Coverage | Length | Turns 90° | Turns 180° | Overlap")
    for name, result in metrics.items():
        print(
            f"{name} | {result['coverage']:.3f} | {result['length']} | "
            f"{result['turns90']} | {result['turns180']} | {result['overlap']:.3f}"
        )
    print(f"STC missed cells: {len(stc_missed)} / {len(reachable)}")
    print(f"Đã tạo file tại: {output}")


if __name__ == "__main__":
    main()
