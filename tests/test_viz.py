from pathlib import Path

import numpy as np
import pytest

from src.viz import draw_path, draw_visits, write_animation


def test_draw_path_and_visits_write_images(tmp_path: Path):
    grid = np.array([[True, True, False], [True, True, True]], dtype=bool)
    path = [(0, 0), (0, 1), (1, 1), (1, 1)]

    path_file = tmp_path / "path.png"
    visits_file = tmp_path / "visits.png"
    draw_path(grid, path, path_file)
    draw_visits(grid, path, visits_file)

    assert path_file.stat().st_size > 0
    assert visits_file.stat().st_size > 0


def test_write_animation_writes_gif(tmp_path: Path):
    output = tmp_path / "coverage.gif"
    write_animation(np.ones((2, 2), dtype=bool), [(0, 0), (0, 1), (1, 1)], output)
    assert output.stat().st_size > 0


def test_animation_rejects_unknown_extension(tmp_path: Path):
    with pytest.raises(ValueError, match=r"\.gif|\.mp4"):
        write_animation(np.ones((1, 1), dtype=bool), [(0, 0)], tmp_path / "coverage.webm")
