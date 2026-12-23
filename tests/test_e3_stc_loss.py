import csv
from pathlib import Path

from experiments.e3_stc_loss import (
    CSV_COLUMNS,
    MISSED_COLUMNS,
    OBSTACLE_DENSITIES,
    RESOLUTION_FACTORS,
    build_aligned_map,
    build_misaligned_map,
    run_e3,
)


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

    misaligned_seed0 = next(r for r in misaligned_rows if int(r["seed"]) == 0)
    assert len(missed_rows) == int(misaligned_seed0["missed_cells_count"])
    assert all(r["case"] == "misaligned" for r in missed_rows)
