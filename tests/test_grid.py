from pathlib import Path

import numpy as np

from src.grid import (
    component_mask,
    downsample,
    load_movingai,
    random_obstacles,
    sample_start,
    start_in_free_coarse,
)


def test_load_movingai_marks_only_dot_and_g_as_free(tmp_path: Path):
    map_path = tmp_path / "tiny.map"
    map_path.write_text(
        "type octile\nheight 2\nwidth 3\nmap\n.G@\nT.O\n",
        encoding="utf-8",
    )
    grid = load_movingai(map_path)
    assert grid.shape == (2, 3)
    assert grid.tolist() == [
        [True, True, False],
        [False, True, False],
    ]


def test_downsample_blocks_a_cell_when_any_child_is_blocked():
    grid = np.array(
        [
            [True, True, True, True, False],
            [True, False, True, True, True],
            [True, True, True, True, True],
            [True, True, True, True, True],
            [True, True, True, True, True],
        ],
        dtype=bool,
    )
    coarse = downsample(grid, 2)
    assert coarse.shape == (2, 2)
    assert coarse.tolist() == [
        [False, True],
        [True, True],
    ]


def test_component_mask_excludes_free_cells_behind_a_wall():
    grid = np.array(
        [
            [True, True, False, True],
            [True, True, False, True],
        ],
        dtype=bool,
    )
    mask = component_mask(grid, (0, 0))
    assert mask.tolist() == [
        [True, True, False, False],
        [True, True, False, False],
    ]


def test_random_obstacles_and_sample_start_repeat_for_the_same_seed():
    first = random_obstacles(8, 9, 0.3, seed=7)
    second = random_obstacles(8, 9, 0.3, seed=7)
    assert np.array_equal(first, second)
    assert random_obstacles(4, 4, 0.0, seed=1).all()
    assert not random_obstacles(4, 4, 1.0, seed=1).any()
    assert not np.array_equal(
        random_obstacles(16, 16, 0.5, seed=1),
        random_obstacles(16, 16, 0.5, seed=2),
    )

    grid = np.zeros((2, 3), dtype=bool)
    grid[0:2, 0:2] = True
    grid[0, 2] = True
    starts = {sample_start(grid, seed) for seed in range(40)}
    assert starts <= {(0, 0), (0, 1), (1, 0), (1, 1)}
    assert sample_start(grid, seed=3) == sample_start(grid, seed=3)
    assert start_in_free_coarse(grid, sample_start(grid, seed=3))

    only = np.array([[True]], dtype=bool)
    assert sample_start(only, seed=0) == (0, 0)
    assert not start_in_free_coarse(only, (0, 0))
