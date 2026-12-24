import csv
from collections import Counter
from pathlib import Path

from matplotlib.axes import Axes
import pytest

from experiments import e3_stc_loss
from experiments.e3_stc_loss import (
    CSV_COLUMNS,
    MISSED_COLUMNS,
    OBSTACLE_DENSITIES,
    RESOLUTION_FACTORS,
    build_aligned_map,
    build_misaligned_map,
    run_e3,
)
from src.algos import stc


def test_e3_aligned_and_misaligned_have_same_free_cell_count():
    aligned = build_aligned_map()
    misaligned = build_misaligned_map()
    assert aligned.shape == misaligned.shape == (16, 16)
    assert int(aligned.sum()) == int(misaligned.sum())


def test_e3_run_writes_csvs_and_figures(tmp_path: Path):
    outputs = run_e3(output_dir=tmp_path, seeds=[0, 1], base_size=64, density_size=32)

    for path in outputs.values():
        assert path.exists()
        assert path.stat().st_size > 0

    with outputs["runs_csv"].open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == CSV_COLUMNS
        rows = list(reader)

    expected_rows = (len(RESOLUTION_FACTORS) + len(OBSTACLE_DENSITIES) + 2) * 2
    assert len(rows) == expected_rows

    aligned_rows = [r for r in rows if r["case"] == "aligned"]
    misaligned_rows = [r for r in rows if r["case"] == "misaligned"]
    assert len(aligned_rows) == 2
    assert len(misaligned_rows) == 2

    for row in aligned_rows:
        assert row["valid"] == "true"
        assert float(row["coverage"]) == 1.0
        assert int(row["missed_cells_count"]) == 0

    for row in misaligned_rows:
        assert row["valid"] == "true"
        assert 0.0 < float(row["coverage"]) < 1.0
        assert int(row["missed_cells_count"]) > 0

    with outputs["missed_csv"].open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == MISSED_COLUMNS
        missed_rows = list(reader)

    missed_counts = Counter((r["case"], r["seed"]) for r in missed_rows)
    for row in rows:
        if row["valid"] == "true":
            assert missed_counts[(row["case"], row["seed"])] == int(row["missed_cells_count"])


def test_e3_continues_when_downsampled_grid_has_no_free_cell(tmp_path: Path):
    outputs = run_e3(output_dir=tmp_path, seeds=[0], base_size=16, density_size=16)

    with outputs["runs_csv"].open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 13
    error_rows = [r for r in rows if r["error"] != ""]
    valid_rows = [r for r in rows if r["valid"] == "true"]
    assert len(error_rows) == 1
    assert error_rows[0]["case"] == "downsample_f8"
    assert error_rows[0]["coverage"] == ""
    assert len(valid_rows) == 12


def test_e3_continues_when_planner_raises_on_first_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    real_plan = stc.plan
    calls = [0]

    def flaky_plan(grid, start, seed: int, tree: str = "dfs", counters=None):
        calls[0] += 1
        if calls[0] == 1:
            raise RuntimeError("boom on first call")
        return real_plan(grid, start, seed=seed, tree=tree, counters=counters)

    monkeypatch.setattr(e3_stc_loss.stc, "plan", flaky_plan)

    outputs = run_e3(output_dir=tmp_path, seeds=[0], base_size=64, density_size=32)

    with outputs["runs_csv"].open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 13
    error_rows = [r for r in rows if r["error"] != ""]
    valid_rows = [r for r in rows if r["valid"] == "true"]
    assert len(error_rows) == 1
    assert "RuntimeError: boom on first call" in error_rows[0]["error"]
    assert error_rows[0]["coverage"] == ""
    assert len(valid_rows) == 12


def test_e3_skips_invalid_seed_for_figure_and_missed_csv(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    real_plan = stc.plan
    real_draw_missed = e3_stc_loss.draw_missed
    misaligned_grid = build_misaligned_map()
    captured_titles: dict[str, str] = {}

    def invalid_on_misaligned_seed0(grid, start, seed: int, tree: str = "dfs", counters=None):
        if seed == 0 and grid.shape == misaligned_grid.shape and (grid == misaligned_grid).all():
            return [start, start]
        return real_plan(grid, start, seed=seed, tree=tree, counters=counters)

    def spy_draw_missed(grid, path, missed, out_path, title="Missed cells", show_coarse_grid=False):
        captured_titles[Path(out_path).name] = title
        return real_draw_missed(grid, path, missed, out_path, title=title, show_coarse_grid=show_coarse_grid)

    monkeypatch.setattr(e3_stc_loss.stc, "plan", invalid_on_misaligned_seed0)
    monkeypatch.setattr(e3_stc_loss, "draw_missed", spy_draw_missed)

    outputs = run_e3(output_dir=tmp_path, seeds=[0, 1], base_size=64, density_size=32)

    misaligned_title = captured_titles["e3_stc_misaligned.png"]
    assert "71.4%" in misaligned_title
    assert "missed=64" in misaligned_title

    with outputs["missed_csv"].open(newline="", encoding="utf-8") as handle:
        missed_rows = list(csv.DictReader(handle))
    assert not any(r["case"] == "misaligned" and r["seed"] == "0" for r in missed_rows)
    assert sum(1 for r in missed_rows if r["case"] == "misaligned" and r["seed"] == "1") == 64


def test_e3_records_tree_strategy_in_csv(tmp_path: Path):
    outputs = run_e3(output_dir=tmp_path, seeds=[0], base_size=64, density_size=32, tree="prim_random")

    with outputs["runs_csv"].open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 13
    assert all(r["tree"] == "prim_random" for r in rows)


def test_e3_density_curve_title_uses_actual_resolution(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    titles: list[str] = []
    real_set_title = Axes.set_title

    def spy_set_title(self, label, *args, **kwargs):
        titles.append(str(label))
        return real_set_title(self, label, *args, **kwargs)

    monkeypatch.setattr(Axes, "set_title", spy_set_title)

    run_e3(output_dir=tmp_path, seeds=[0], base_size=64, density_size=32)

    assert any("obstacle density" in t and "32x32" in t for t in titles)
