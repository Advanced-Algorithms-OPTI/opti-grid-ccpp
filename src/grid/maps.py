"""Load, generate, and narrow maps. True means a free cell."""

from collections import deque
from pathlib import Path

import numpy as np

Cell = tuple[int, int]

# North, east, south, west. Row 0 is the top of the map.
DIRECTIONS: tuple[Cell, ...] = ((-1, 0), (0, 1), (1, 0), (0, -1))

_PASSABLE = frozenset(".G")


def load_movingai(path: str | Path) -> np.ndarray:
    """Read a MovingAI ``.map`` file into a bool grid, shape ``(height, width)``."""
    text = Path(path).read_text(encoding="utf-8")
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    height: int | None = None
    width: int | None = None
    map_at: int | None = None
    for index, line in enumerate(lines):
        if line == "map":
            map_at = index
            break
        key, _, value = line.partition(" ")
        if key == "height":
            height = int(value)
        elif key == "width":
            width = int(value)
    if height is None or width is None or map_at is None:
        raise ValueError(f"{path} is missing height, width, or the map marker")
    rows = lines[map_at + 1 : map_at + 1 + height]
    if len(rows) != height or any(len(row) != width for row in rows):
        raise ValueError(f"{path} map body is not {height}x{width}")
    grid = np.array([[char in _PASSABLE for char in row] for row in rows], dtype=bool)
    return grid


def random_obstacles(height: int, width: int, density: float, seed: int) -> np.ndarray:
    """Each cell is blocked with probability ``density``. The same seed repeats."""
    if height <= 0 or width <= 0:
        raise ValueError("height and width must be positive")
    if not 0.0 <= density <= 1.0:
        raise ValueError("density must be between 0 and 1")
    rng = np.random.default_rng(seed)
    blocked = rng.random((height, width)) < density
    return ~blocked


def downsample(grid: np.ndarray, factor: int) -> np.ndarray:
    """A coarse cell is free only when every fine cell in its block is free.

    Rows or columns that do not fill a whole block are dropped.
    """
    if factor < 1:
        raise ValueError("factor must be at least 1")
    array = np.asarray(grid, dtype=bool)
    if array.ndim != 2:
        raise ValueError("grid must be 2-D")
    out_h = array.shape[0] // factor
    out_w = array.shape[1] // factor
    if out_h == 0 or out_w == 0:
        return np.zeros((out_h, out_w), dtype=bool)
    trimmed = array[: out_h * factor, : out_w * factor]
    blocks = trimmed.reshape(out_h, factor, out_w, factor)
    return blocks.all(axis=(1, 3))


def component_mask(grid: np.ndarray, start: Cell) -> np.ndarray:
    """Free cells reachable from ``start`` by 4-connected steps."""
    array = np.asarray(grid, dtype=bool)
    if array.ndim != 2:
        raise ValueError("grid must be 2-D")
    mask = np.zeros(array.shape, dtype=bool)
    row, col = int(start[0]), int(start[1])
    if not _inside(array.shape, row, col) or not array[row, col]:
        return mask
    mask[row, col] = True
    queue: deque[Cell] = deque([(row, col)])
    while queue:
        row, col = queue.popleft()
        for d_row, d_col in DIRECTIONS:
            next_row = row + d_row
            next_col = col + d_col
            if (
                _inside(array.shape, next_row, next_col)
                and array[next_row, next_col]
                and not mask[next_row, next_col]
            ):
                mask[next_row, next_col] = True
                queue.append((next_row, next_col))
    return mask


def start_in_free_coarse(grid: np.ndarray, cell: Cell) -> bool:
    """True when ``cell`` sits in a fully free 2×2 block aligned at (0, 0)."""
    array = np.asarray(grid, dtype=bool)
    row, col = int(cell[0]), int(cell[1])
    if not _inside(array.shape, row, col):
        return False
    origin_row = (row // 2) * 2
    origin_col = (col // 2) * 2
    if origin_row + 1 >= array.shape[0] or origin_col + 1 >= array.shape[1]:
        return False
    return bool(array[origin_row : origin_row + 2, origin_col : origin_col + 2].all())


def sample_start(grid: np.ndarray, seed: int) -> Cell:
    """Pick a free cell, preferring cells inside a fully free 2×2 coarse cell."""
    array = np.asarray(grid, dtype=bool)
    if array.ndim != 2:
        raise ValueError("grid must be 2-D")
    preferred = _free_cells(array, coarse_only=True)
    pool = preferred if preferred else _free_cells(array, coarse_only=False)
    if not pool:
        raise ValueError("grid has no free cell")
    rng = np.random.default_rng(seed)
    return pool[int(rng.integers(0, len(pool)))]


def _free_cells(grid: np.ndarray, coarse_only: bool) -> list[Cell]:
    rows, cols = np.nonzero(grid)
    cells = [(int(row), int(col)) for row, col in zip(rows, cols)]
    if not coarse_only:
        return cells
    return [cell for cell in cells if start_in_free_coarse(grid, cell)]


def _inside(shape: tuple[int, ...], row: int, col: int) -> bool:
    return 0 <= row < shape[0] and 0 <= col < shape[1]
