import numpy as np
import pytest

from src.viz import draw_coverage_curves, write_comparison_animation


def test_comparison_visualizers_write_outputs_for_shared_start(tmp_path):
    grid = np.ones((2, 3), dtype=bool)
    paths = {
        "first": [(0, 0), (0, 1), (0, 2)],
        "second": [(0, 0), (1, 0), (1, 1), (1, 2)],
    }
    animation = tmp_path / "comparison.gif"
    chart = tmp_path / "coverage.png"

    write_comparison_animation(grid, paths, animation)
    draw_coverage_curves(grid, paths, chart)

    assert animation.is_file() and animation.stat().st_size > 0
    assert chart.is_file() and chart.stat().st_size > 0


@pytest.mark.parametrize("visualizer", [draw_coverage_curves, write_comparison_animation])
def test_comparison_visualizers_reject_different_starts(tmp_path, visualizer):
    grid = np.ones((2, 2), dtype=bool)
    paths = {"first": [(0, 0)], "second": [(1, 1)]}
    output = tmp_path / ("comparison.gif" if visualizer is write_comparison_animation else "coverage.png")

    with pytest.raises(ValueError, match="same start"):
        visualizer(grid, paths, output)


def test_comparison_animation_requires_multiple_paths(tmp_path):
    with pytest.raises(ValueError, match="at least two paths"):
        write_comparison_animation(
            np.ones((1, 1), dtype=bool), {"only": [(0, 0)]}, tmp_path / "one.gif"
        )
