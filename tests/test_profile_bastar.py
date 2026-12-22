import numpy as np
import pytest

import scripts.profile_bastar as profile_bastar
from src.algos.bastar import plan_with_stats as real_plan_with_stats


def test_profile_script_evaluates_against_unmodified_grid(monkeypatch):
    grid = np.ones((1, 2), dtype=bool)
    original = grid.copy()

    def one_map():
        return [("test", grid, (0, 0))]

    def mutating_planner(planner_grid, start, seed):
        planner_grid[0, 1] = False
        return real_plan_with_stats(planner_grid, start, seed)

    monkeypatch.setattr(profile_bastar, "maps", one_map)
    monkeypatch.setattr(profile_bastar, "plan_with_stats", mutating_planner)

    with pytest.raises(RuntimeError, match="không phủ hợp lệ"):
        profile_bastar.main()

    assert np.array_equal(grid, original)
