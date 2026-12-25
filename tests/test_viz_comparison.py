import numpy as np
import pytest

import src.viz.draw as draw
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


@pytest.mark.parametrize("visualizer", [draw_coverage_curves, write_comparison_animation])
@pytest.mark.parametrize(
    ("grid", "bad_path"),
    [
        (np.array([[True, False, True]]), [(0, 0), (0, 2)]),
        (np.array([[True, False, True]]), [(0, 0), (0, 1)]),
        (np.ones((1, 3), dtype=bool), [(0, 0), (0, 2)]),
        (np.ones((1, 3), dtype=bool), [(0, 0), (0, 1.5)]),
    ],
    ids=["jump-over-obstacle", "enter-obstacle", "non-neighbor", "fractional-cell"],
)
def test_comparison_visualizers_reject_invalid_paths_before_writing(
    tmp_path, visualizer, grid, bad_path
):
    output = tmp_path / ("comparison.gif" if visualizer is write_comparison_animation else "coverage.png")
    paths = {"first": [(0, 0)], "second": bad_path}

    with pytest.raises(ValueError, match="invalid path 'second'"):
        visualizer(grid, paths, output)
    assert not output.exists()


def test_comparison_animation_places_step_label_outside_grid(monkeypatch, tmp_path):
    captured = {}

    class ImmediateAnimation:
        def __init__(self, figure, update, frames, **_kwargs):
            captured.update(figure=figure, update=update, frames=frames)

        def save(self, _output, writer):
            captured["update"](0)
            captured["update"](captured["frames"] - 1)
            captured["figure"].canvas.draw()

    monkeypatch.setattr(draw, "FuncAnimation", ImmediateAnimation)
    paths = {
        "STC": [(0, 0), (0, 1)],
        "Wavefront": [(0, 0), (1, 0), (1, 1)],
        "BA*": [(0, 0), (0, 1), (1, 1), (1, 0)],
    }
    draw.write_comparison_animation(
        np.ones((2, 2), dtype=bool), paths, tmp_path / "labels.gif"
    )

    for axis, (name, path) in zip(captured["figure"].axes, paths.items()):
        assert axis.get_title(loc="right") == f"{len(path) - 1} bước"
        robot = axis.lines[1]
        label = axis._right_title
        assert not label.get_window_extent().overlaps(robot.get_window_extent())
        assert not label.get_window_extent().overlaps(axis.title.get_window_extent())
