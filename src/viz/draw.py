"""Matplotlib visualizations for grid paths and coverage progress."""

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.colors import ListedColormap

Cell = tuple[int, int]

_GRID_COLORS = ListedColormap(("#252525", "#f4f1e8"))
_PATH_COLOR = "#1769aa"
_START_COLOR = "#d32f2f"


def draw_path(grid: np.ndarray, path: Sequence[Cell], out_path: str | Path) -> None:
    """Save a map with free cells, obstacles, the path, and its start cell."""
    array, cells = _validate_inputs(grid, path)
    figure, axes = _new_figure(array)
    try:
        _draw_path_overlay(axes, cells)
        axes.set_title("Path")
        figure.savefig(out_path, bbox_inches="tight", dpi=150)
    finally:
        plt.close(figure)


def draw_visits(grid: np.ndarray, path: Sequence[Cell], out_path: str | Path) -> None:
    """Save a heatmap showing how many times the path visits each cell."""
    array, cells = _validate_inputs(grid, path)
    visits = np.zeros(array.shape, dtype=int)
    for row, col in cells:
        visits[row, col] += 1

    figure, axes = _new_figure(array)
    try:
        heatmap = np.ma.masked_where(~array, visits)
        image = axes.imshow(heatmap, cmap="magma", origin="upper", interpolation="none")
        _draw_grid_lines(axes, array)
        if cells:
            axes.plot([cells[0][1]], [cells[0][0]], marker="*", color=_START_COLOR, markersize=12)
        axes.set_title("Visit count")
        figure.colorbar(image, ax=axes, label="Visits")
        figure.savefig(out_path, bbox_inches="tight", dpi=150)
    finally:
        plt.close(figure)


def write_animation(grid: np.ndarray, path: Sequence[Cell], out_path: str | Path) -> None:
    """Write a GIF or MP4 whose frames progressively reveal the path.

    The output format is selected from ``out_path``'s suffix. GIF output uses
    Pillow; MP4 output requires an available ffmpeg executable.
    """
    array, cells = _validate_inputs(grid, path)
    if not cells:
        raise ValueError("path must contain at least one cell for an animation")
    output = Path(out_path)
    suffix = output.suffix.lower()
    if suffix not in {".gif", ".mp4"}:
        raise ValueError("animation output must have a .gif or .mp4 extension")

    figure, axes = _new_figure(array)
    try:
        line, = axes.plot([], [], color=_PATH_COLOR, linewidth=2.5)
        robot, = axes.plot([], [], marker="o", color=_START_COLOR, markersize=7)
        title = axes.set_title("Coverage progress")

        def update(frame: int):
            current = cells[: frame + 1]
            line.set_data([cell[1] for cell in current], [cell[0] for cell in current])
            robot.set_data([current[-1][1]], [current[-1][0]])
            title.set_text(f"Coverage progress ({len(set(current))}/{int(array.sum())} cells)")
            return line, robot, title

        animation = FuncAnimation(
            figure,
            update,
            frames=len(cells),
            interval=250,
            blit=True,
            repeat=False,
        )
        if suffix == ".gif":
            animation.save(output, writer=PillowWriter(fps=4))
        else:
            animation.save(output, writer=FFMpegWriter(fps=4))
    finally:
        plt.close(figure)


def _validate_inputs(grid: np.ndarray, path: Iterable[Cell]):
    array = np.asarray(grid, dtype=bool)
    if array.ndim != 2:
        raise ValueError("grid must be a 2-D array")
    cells = tuple((int(cell[0]), int(cell[1])) for cell in path)
    height, width = array.shape
    if any(not (0 <= row < height and 0 <= col < width) for row, col in cells):
        raise ValueError("path contains a cell outside the grid")
    return array, cells


def _new_figure(grid: np.ndarray):
    height, width = grid.shape
    figure, axes = plt.subplots(figsize=(max(4, width / 2), max(4, height / 2)))
    _draw_grid(axes, grid)
    axes.set_xlim(-0.5, width - 0.5)
    axes.set_ylim(height - 0.5, -0.5)
    axes.set_aspect("equal")
    return figure, axes


def _draw_grid(axes, grid: np.ndarray) -> None:
    axes.imshow(grid, cmap=_GRID_COLORS, origin="upper", interpolation="none", vmin=0, vmax=1)
    _draw_grid_lines(axes, grid)


def _draw_grid_lines(axes, grid: np.ndarray) -> None:
    axes.set_xticks(np.arange(-0.5, grid.shape[1], 1), minor=True)
    axes.set_yticks(np.arange(-0.5, grid.shape[0], 1), minor=True)
    axes.grid(which="minor", color="#bdbdbd", linewidth=0.35)
    axes.tick_params(which="minor", bottom=False, left=False, labelbottom=False, labelleft=False)
    axes.set_xlabel("Column")
    axes.set_ylabel("Row")


def _draw_path_overlay(axes, path: tuple[Cell, ...]) -> None:
    if not path:
        return
    axes.plot(
        [cell[1] for cell in path],
        [cell[0] for cell in path],
        color=_PATH_COLOR,
        linewidth=2.5,
        marker="o",
        markersize=3,
    )
    axes.plot([path[0][1]], [path[0][0]], marker="*", color=_START_COLOR, markersize=13)
