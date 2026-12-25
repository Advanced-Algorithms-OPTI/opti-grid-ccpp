"""Matplotlib visualizations for grid paths and coverage progress."""

from pathlib import Path
from collections import deque
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from src.eval import evaluate

Cell = tuple[int, int]

_GRID_COLORS = ListedColormap(("#252525", "#f4f1e8"))
_MISSED_COLORS = ListedColormap(("#f57c00",))
_PATH_COLOR = "#1769aa"
_START_COLOR = "#d32f2f"
_COMPARISON_COLORS = ("#168a72", "#1769aa", "#d65a31")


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


def draw_missed(
    grid: np.ndarray,
    path: Sequence[Cell],
    missed: Iterable[Cell],
    out_path: str | Path,
    title: str = "Missed cells",
    show_coarse_grid: bool = False,
) -> None:
    """Save a map highlighting reachable free cells missed by the path."""
    array, cells = _validate_inputs(grid, path)
    missed_cells = tuple((int(cell[0]), int(cell[1])) for cell in missed)
    height, width = array.shape
    if any(not (0 <= row < height and 0 <= col < width) for row, col in missed_cells):
        raise ValueError("missed contains a cell outside the grid")

    figure, axes = _new_figure(array)
    try:
        if missed_cells:
            missed_mask = np.zeros(array.shape, dtype=bool)
            for row, col in missed_cells:
                missed_mask[row, col] = True
            overlay = np.ma.masked_where(~missed_mask, np.ones(array.shape, dtype=int))
            axes.imshow(
                overlay,
                cmap=_MISSED_COLORS,
                origin="upper",
                interpolation="none",
                alpha=0.75,
                vmin=0,
                vmax=1,
            )
            _draw_grid_lines(axes, array)
        if show_coarse_grid:
            _draw_coarse_grid_lines(axes, array)
        _draw_path_overlay(axes, cells)
        axes.set_title(title)
        handles = [
            Patch(facecolor="#252525", edgecolor="#616161", label="Obstacle"),
            Patch(facecolor="#f4f1e8", edgecolor="#616161", label="Free"),
            Patch(facecolor="#f57c00", edgecolor="#616161", alpha=0.75, label=f"Missed ({len(missed_cells)})"),
            Line2D([0], [0], color=_PATH_COLOR, linewidth=2.5, label="STC path"),
            Line2D([0], [0], marker="*", color="none", markerfacecolor=_START_COLOR, markersize=10, label="Start"),
        ]
        axes.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=True)
        figure.savefig(out_path, bbox_inches="tight", dpi=150)
    finally:
        plt.close(figure)


def draw_coverage_curves(
    grid: np.ndarray,
    paths: dict[str, Sequence[Cell]],
    out_path: str | Path,
) -> None:
    """Plot cumulative unique-cell coverage versus steps for several paths."""
    array = np.asarray(grid, dtype=bool)
    if array.ndim != 2 or not paths:
        raise ValueError("grid must be 2-D and paths must not be empty")
    checked: dict[str, tuple[Cell, ...]] = {}
    starts = set()
    for name, path in paths.items():
        raw = list(path)
        if not raw:
            raise ValueError(f"path {name!r} must not be empty")
        if not evaluate(array, raw[0], raw)["valid"]:
            raise ValueError(f"invalid path {name!r}")
        _, cells = _validate_inputs(array, raw)
        checked[name] = cells
        starts.add(cells[0])
    if len(starts) != 1:
        raise ValueError("all paths must use the same start cell")

    denominator = _reachable_free_count(array, next(iter(starts)))
    colors = dict(zip(checked, _COMPARISON_COLORS))
    figure, axes = plt.subplots(figsize=(9, 5.2))
    try:
        for name, cells in checked.items():
            seen: set[Cell] = set()
            coverage = []
            for cell in cells:
                seen.add(cell)
                coverage.append(100 * len(seen) / denominator)
            axes.plot(
                range(len(cells)), coverage, label=name,
                color=colors.get(name, "#777777"), linewidth=2.5,
            )
        axes.set(
            xlabel="Số bước đã đi",
            ylabel="Coverage tích lũy (%)",
            ylim=(0, 105),
            title="Tiến độ phủ trên cùng một bản đồ và điểm bắt đầu",
        )
        axes.grid(True, alpha=0.25)
        axes.legend(frameon=True)
        figure.tight_layout()
        figure.savefig(out_path, dpi=180, bbox_inches="tight")
    finally:
        plt.close(figure)


def write_comparison_animation(
    grid: np.ndarray,
    paths: dict[str, Sequence[Cell]],
    out_path: str | Path,
) -> None:
    """Write a synchronized side-by-side animation for paths on one map.

    Every panel uses the same grid and start. Each panel advances one path
    step per frame; a path that finishes early stays visible while the others
    continue. The output suffix selects GIF or MP4, as in :func:`write_animation`.
    """
    array = np.asarray(grid, dtype=bool)
    if array.ndim != 2 or len(paths) < 2:
        raise ValueError("grid must be 2-D and at least two paths are required")
    checked: dict[str, tuple[Cell, ...]] = {}
    starts = set()
    for name, path in paths.items():
        raw = list(path)
        if not raw:
            raise ValueError(f"path {name!r} must not be empty")
        if not evaluate(array, raw[0], raw)["valid"]:
            raise ValueError(f"invalid path {name!r}")
        _, cells = _validate_inputs(array, raw)
        checked[name] = cells
        starts.add(cells[0])
    if len(starts) != 1:
        raise ValueError("all paths must use the same start cell")

    output = Path(out_path)
    if output.suffix.lower() not in {".gif", ".mp4"}:
        raise ValueError("animation output must have a .gif or .mp4 extension")
    denominator = _reachable_free_count(array, next(iter(starts)))
    colors = dict(zip(checked, _COMPARISON_COLORS))
    figure, axes_array = plt.subplots(
        1, len(checked), figsize=(5 * len(checked), 5), squeeze=False
    )
    axes = axes_array[0]
    artists = []
    for axis, (name, cells) in zip(axes, checked.items()):
        _draw_grid(axis, array)
        axis.set_xlim(-0.5, array.shape[1] - 0.5)
        axis.set_ylim(array.shape[0] - 0.5, -0.5)
        axis.set_aspect("equal")
        line, = axis.plot([], [], color=colors.get(name, "#777777"), linewidth=2.4)
        robot, = axis.plot([], [], marker="o", color=_START_COLOR, markersize=6)
        title = axis.set_title(name)
        progress = axis.set_title("0 bước", loc="right", fontsize=10)
        artists.append((name, cells, line, robot, title, progress))
    figure.tight_layout()

    def update(frame: int):
        changed = []
        for name, cells, line, robot, title, progress in artists:
            current = cells[: min(frame + 1, len(cells))]
            line.set_data([cell[1] for cell in current], [cell[0] for cell in current])
            robot.set_data([current[-1][1]], [current[-1][0]])
            percent = 100 * len(set(current)) / denominator
            title.set_text(f"{name}  |  {percent:.0f}%")
            progress.set_text(f"{len(current) - 1} bước")
            changed.extend((line, robot, title, progress))
        return changed

    animation = FuncAnimation(
        figure, update, frames=max(map(len, checked.values())),
        interval=250, blit=False, repeat=False,
    )
    try:
        if output.suffix.lower() == ".gif":
            animation.save(output, writer=PillowWriter(fps=4))
        else:
            animation.save(output, writer=FFMpegWriter(fps=4))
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


def _reachable_free_count(grid: np.ndarray, start: Cell) -> int:
    """Count the 4-connected free component used by coverage metrics."""
    row, col = start
    if not (0 <= row < grid.shape[0] and 0 <= col < grid.shape[1]) or not grid[row, col]:
        raise ValueError("all paths must start on a free in-bounds cell")
    seen = {start}
    queue = deque([start])
    while queue:
        current_row, current_col = queue.popleft()
        for d_row, d_col in ((-1, 0), (0, 1), (1, 0), (0, -1)):
            neighbor = current_row + d_row, current_col + d_col
            nr, nc = neighbor
            if (
                0 <= nr < grid.shape[0]
                and 0 <= nc < grid.shape[1]
                and grid[nr, nc]
                and neighbor not in seen
            ):
                seen.add(neighbor)
                queue.append(neighbor)
    return len(seen)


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


def _draw_coarse_grid_lines(axes, grid: np.ndarray) -> None:
    height, width = grid.shape
    for x in np.arange(-0.5, width + 0.5, 2):
        axes.axvline(x, color="#6d6d6d", linewidth=0.85, linestyle="--", alpha=0.6)
    for y in np.arange(-0.5, height + 0.5, 2):
        axes.axhline(y, color="#6d6d6d", linewidth=0.85, linestyle="--", alpha=0.6)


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
