import csv
import subprocess
import sys
from pathlib import Path

import pytest

from experiments.e2_scaling import (
    analyze_csv,
    fit_log_log,
    fit_scaling,
    run_experiment,
    summarize_scaling,
)
from src.runner.run import COLUMNS as RUNNER_COLUMNS

ROOT = Path(__file__).resolve().parents[1]
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _runner_row(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {col: "" for col in RUNNER_COLUMNS}
    base.update(
        {
            "algo": "stc",
            "family": "e2_open",
            "resolution": 32,
            "seed": 0,
            "start": "0,0",
            "start_in_free_coarse": "true",
            "valid": "true",
            "coverage": 1.0,
            "length": 1023,
            "turns90": 100,
            "turns180": 0,
            "overlap": 0.0,
            "runtime_s": 0.001,
            "nodes": 256,
            "peak_memory_bytes": 1024,
            "timeout": "false",
            "error": "",
            "python": "3.11.4",
            "libraries": "numpy==2.2.2;scipy==1.15.2",
            "platform": "TestOS-1.0",
        }
    )
    base.update(overrides)
    return base


def _write_csv(path: Path, rows: list[dict[str, object]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(RUNNER_COLUMNS), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def test_fit_log_log_exact_power_laws_and_validation():
    ns = [32**2, 64**2, 128**2, 256**2]
    linear_y = [2.5e-6 * n for n in ns]
    fit_lin = fit_log_log(ns, linear_y)
    assert fit_lin.slope == pytest.approx(1.0, abs=1e-9)
    assert fit_lin.slope_minus_1 == pytest.approx(0.0, abs=1e-9)
    assert fit_lin.r_squared == pytest.approx(1.0, abs=1e-9)
    assert fit_lin.n_points == 4

    super_y = [1e-7 * (n ** 1.5) for n in ns]
    fit_sup = fit_log_log(ns, super_y)
    assert fit_sup.slope == pytest.approx(1.5, abs=1e-9)
    assert fit_sup.slope_minus_1 == pytest.approx(0.5, abs=1e-9)
    assert fit_sup.r_squared == pytest.approx(1.0, abs=1e-9)

    with pytest.raises(ValueError):
        fit_log_log([1024], [1.0])
    with pytest.raises(ValueError):
        fit_log_log([1024, 4096], [0.0, 1.0])
    with pytest.raises(ValueError):
        fit_log_log([1024, 1024], [1.0, 2.0])


def test_summarize_fit_and_regenerate_plots_from_csv(tmp_path: Path):
    rows: list[dict[str, object]] = []
    for side in (32, 64, 128, 256):
        n = side * side
        for seed in range(5):
            # stc: linear runtime and nodes = N / 4
            rows.append(
                _runner_row(
                    algo="stc",
                    resolution=side,
                    seed=seed,
                    length=n - 1,
                    nodes=n // 4,
                    runtime_s=1e-6 * n * (1.0 + 0.01 * (seed - 2)),
                )
            )
            # bastar: blank nodes, superlinear runtime ~ N^1.2, cells traversed = N
            rows.append(
                _runner_row(
                    algo="bastar",
                    resolution=side,
                    seed=seed,
                    length=n - 1,
                    nodes="",
                    runtime_s=2e-6 * (n ** 1.2) * (1.0 + 0.01 * (seed - 2)),
                )
            )
    # Add one invalid row and one timeout row to confirm they are excluded from medians
    rows.append(
        _runner_row(
            algo="stc",
            resolution=32,
            seed=99,
            valid="false",
            runtime_s=999.0,
            nodes=999999,
        )
    )
    rows.append(
        _runner_row(
            algo="stc",
            resolution=32,
            seed=100,
            valid="",
            timeout="true",
            error="timeout",
            runtime_s=120.0,
            nodes="",
        )
    )

    raw_csv = _write_csv(tmp_path / "e2_scaling_runs.csv", rows)
    points = summarize_scaling(rows)
    stc_32 = next(p for p in points if p.algo == "stc" and p.side == 32)
    assert stc_32.n_total == 7
    assert stc_32.n_valid == 5
    assert stc_32.n_invalid == 1
    assert stc_32.n_timeout == 1
    assert stc_32.median_runtime_s == pytest.approx(1e-6 * 1024)
    assert stc_32.median_nodes == pytest.approx(256.0)

    fits = fit_scaling(points)
    fit_map = {(f.algo, f.metric): f for f in fits}
    assert fit_map[("stc", "runtime_s")].slope == pytest.approx(1.0, abs=1e-6)
    assert fit_map[("stc", "runtime_s")].vs_linear == "near_O(N)"
    assert fit_map[("stc", "nodes")].slope == pytest.approx(1.0, abs=1e-6)
    assert fit_map[("bastar", "runtime_s")].slope == pytest.approx(1.2, abs=1e-6)
    assert fit_map[("bastar", "runtime_s")].vs_linear == "superlinear_gt_O(N)"
    assert fit_map[("bastar", "cells_traversed")].slope == pytest.approx(1.0, abs=1e-6)

    out_dir = tmp_path / "regen"
    written = analyze_csv(raw_csv, out_dir)
    assert written["summary_csv"].is_file()
    assert written["fits_csv"].is_file()
    assert written["plot_stc"].is_file()
    assert written["plot_bastar"].is_file()
    assert written["plot_stc"].read_bytes().startswith(PNG_MAGIC)
    assert written["plot_bastar"].read_bytes().startswith(PNG_MAGIC)

    # Machine configuration is recorded inside the CSV files
    with written["fits_csv"].open("r", newline="", encoding="utf-8") as handle:
        fit_rows = list(csv.DictReader(handle))
    assert len(fit_rows) == 4
    assert all(r["platform"] == "TestOS-1.0" for r in fit_rows)
    assert all(r["python"] == "3.11.4" for r in fit_rows)
    assert all(r["processor"] != "" for r in fit_rows)


def test_run_experiment_small_and_cli_from_csv(tmp_path: Path):
    out_dir = tmp_path / "run_out"
    written = run_experiment(
        output_dir=out_dir,
        sides=(8, 16),
        seeds=(0, 1),
        algos=[("stc", "src.algos.stc:plan"), ("bastar", "src.algos.bastar:plan")],
    )
    assert written["raw_csv"].is_file()
    assert written["summary_csv"].is_file()
    assert written["fits_csv"].is_file()
    assert written["plot_stc"].read_bytes().startswith(PNG_MAGIC)
    assert written["plot_bastar"].read_bytes().startswith(PNG_MAGIC)

    # Regenerate into a fresh directory purely from the raw CSV via CLI
    regen_dir = tmp_path / "cli_regen"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "experiments" / "e2_scaling.py"),
            "--from-csv",
            str(written["raw_csv"]),
            "--output-dir",
            str(regen_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (regen_dir / "e2_scaling_summary.csv").is_file()
    assert (regen_dir / "e2_scaling_fits.csv").is_file()
    assert (regen_dir / "e2_scaling_stc.png").read_bytes().startswith(PNG_MAGIC)
    assert (regen_dir / "e2_scaling_bastar.png").read_bytes().startswith(PNG_MAGIC)
