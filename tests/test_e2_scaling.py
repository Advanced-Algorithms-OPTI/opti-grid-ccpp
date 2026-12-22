import csv
import subprocess
import sys
from pathlib import Path
from unittest import mock

import matplotlib.pyplot as plt
import numpy as np
import pytest

from experiments.e2_scaling import (
    _compute_quartile_yerr,
    _parse_algo_arg,
    _plot_panel,
    analyze_csv,
    collect_machine_info,
    e2_family_name,
    fit_log_log,
    fit_scaling,
    main as e2_main,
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
            "processor": "CPU-A",
            "cpu_count": "8",
        }
    )
    base.update(overrides)
    return base


def _write_csv(
    path: Path,
    rows: list[dict[str, object]],
    fieldnames: list[str] | None = None,
) -> Path:
    cols = fieldnames if fieldnames is not None else list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=cols, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in cols})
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
    assert written["plot_stc"].read_bytes().startswith(PNG_MAGIC)
    assert written["plot_bastar"].read_bytes().startswith(PNG_MAGIC)

    with written["fits_csv"].open("r", newline="", encoding="utf-8") as handle:
        fit_rows = list(csv.DictReader(handle))
    assert len(fit_rows) == 4
    assert all(r["family"] == "e2_open" for r in fit_rows)
    assert all(r["platform"] == "TestOS-1.0" for r in fit_rows)
    assert all(r["python"] == "3.11.4" for r in fit_rows)
    assert all(r["processor"] == "CPU-A" for r in fit_rows)
    assert all(r["cpu_count"] == "8" for r in fit_rows)


def test_parse_algo_entries_and_reject_duplicate_aliases(tmp_path: Path):
    """P1 regression: entry points ending in :plan stay distinct and duplicate aliases fail."""
    assert _parse_algo_arg("src.algos.stc:plan") == ("stc", "src.algos.stc:plan")
    assert _parse_algo_arg("src.algos.bastar:plan") == ("bastar", "src.algos.bastar:plan")
    assert _parse_algo_arg("custom.mod:plan") == ("custom.mod:plan", "custom.mod:plan")

    out_dir = tmp_path / "check_algos"
    rc = e2_main(
        [
            "--algos",
            "src.algos.stc:plan",
            "src.algos.bastar:plan",
            "--sides",
            "8",
            "16",
            "--seeds",
            "0",
            "1",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    with (out_dir / "e2_scaling_summary.csv").open("r", newline="", encoding="utf-8") as handle:
        summary_rows = list(csv.DictReader(handle))
    assert len(summary_rows) == 4
    assert {r["algo"] for r in summary_rows} == {"stc", "bastar"}
    assert all(r["n_valid"] == "2" for r in summary_rows)
    assert (out_dir / "e2_scaling_stc.png").read_bytes().startswith(PNG_MAGIC)
    assert (out_dir / "e2_scaling_bastar.png").read_bytes().startswith(PNG_MAGIC)

    dup_dir = tmp_path / "dup_algos"
    rc_dup = e2_main(
        [
            "--algos",
            "a=src.algos.stc:plan",
            "a=src.algos.bastar:plan",
            "--sides",
            "8",
            "16",
            "--seeds",
            "0",
            "--output-dir",
            str(dup_dir),
        ]
    )
    assert rc_dup == 2
    assert not (dup_dir / "e2_scaling_runs.csv").exists()


def test_reject_non_e2_movingai_csv_and_mixed_families(tmp_path: Path):
    """P1 & P2 regression: reject non-E2 CSVs (e.g. MovingAI) and mixed E2 families."""
    movingai_csv = _write_csv(
        tmp_path / "movingai.csv",
        [
            _runner_row(family="room", resolution=1, seed=0, nodes=16, runtime_s=0.002),
            _runner_row(family="room", resolution=2, seed=0, nodes=4, runtime_s=0.001),
        ],
    )
    out_dir = tmp_path / "check_map"
    rc = e2_main(["--from-csv", str(movingai_csv), "--output-dir", str(out_dir)])
    assert rc == 2
    assert not (out_dir / "e2_scaling_fits.csv").exists()

    # Density encoding distinguishes 0 vs 0.2, and mixing both fails clearly
    assert e2_family_name(0.0) == "e2_open"
    assert e2_family_name(0.2) == "e2_random_density_0.2"

    mixed_csv = _write_csv(
        tmp_path / "mixed.csv",
        [
            _runner_row(family="e2_open", resolution=8, seed=0, nodes=16, runtime_s=0.001),
            _runner_row(family="e2_random_density_0.2", resolution=8, seed=0, nodes=10, runtime_s=0.001),
        ],
    )
    with pytest.raises(ValueError, match="Mixed E2 map configurations"):
        analyze_csv(mixed_csv, tmp_path / "mixed_out")


def test_density_recorded_in_family_column(tmp_path: Path):
    """P2 regression: obstacle density is encoded in family across raw/summary/fits CSVs."""
    open_dir = tmp_path / "open"
    obs_dir = tmp_path / "obstacles"
    run_experiment(
        output_dir=open_dir,
        sides=(8, 16),
        seeds=(0, 1),
        density=0.0,
        algos=[("stc", "src.algos.stc:plan")],
    )
    run_experiment(
        output_dir=obs_dir,
        sides=(8, 16),
        seeds=(0, 1),
        density=0.2,
        algos=[("stc", "src.algos.stc:plan")],
    )

    for name in ("e2_scaling_runs.csv", "e2_scaling_summary.csv", "e2_scaling_fits.csv"):
        with (open_dir / name).open("r", newline="", encoding="utf-8") as handle:
            assert {r["family"] for r in csv.DictReader(handle)} == {"e2_open"}
        with (obs_dir / name).open("r", newline="", encoding="utf-8") as handle:
            assert {r["family"] for r in csv.DictReader(handle)} == {"e2_random_density_0.2"}


def test_from_csv_preserves_recorded_cpu_and_handles_legacy_csv(tmp_path: Path):
    """P1 regression: --from-csv uses recorded CPU metadata, never the regenerating host's CPU."""
    run_dir = tmp_path / "machine_a"
    with mock.patch("platform.processor", return_value="CPU-A"), mock.patch("os.cpu_count", return_value=8):
        written = run_experiment(
            output_dir=run_dir,
            sides=(8, 16),
            seeds=(0, 1),
            algos=[("stc", "src.algos.stc:plan")],
        )

    regen_dir = tmp_path / "machine_b"
    with mock.patch("platform.processor", return_value="OtherCPU"), mock.patch("os.cpu_count", return_value=100):
        regen = analyze_csv(written["raw_csv"], regen_dir)

    for key in ("summary_csv", "fits_csv"):
        with regen[key].open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        assert rows
        assert all(r["processor"] == "CPU-A" for r in rows)
        assert all(r["cpu_count"] == "8" for r in rows)

    # Legacy CSV lacking processor and cpu_count resolves to unknown / None
    legacy_rows = [{k: v for k, v in _runner_row().items() if k not in ("processor", "cpu_count")}]
    with mock.patch("platform.processor", return_value="OtherCPU"), mock.patch("os.cpu_count", return_value=100):
        info = collect_machine_info(legacy_rows)
    assert info.processor == "unknown"
    assert info.cpu_count is None

    # Inconsistent CPU metadata across rows is rejected
    bad_rows = [_runner_row(processor="CPU-A", cpu_count="8"), _runner_row(processor="CPU-B", cpu_count="16")]
    with pytest.raises(ValueError, match="Inconsistent CPU metadata"):
        collect_machine_info(bad_rows)


def test_plot_legend_and_asymmetric_quartile_error_bars():
    """P2 regression: legend uses generic 'Median' and errorbar spans exact [Q1, Q3]."""
    # Skewed sample [1, 2, 3, 6, 7] -> Q1=2, median=3, Q3=6 => lower=1, upper=3
    lower, upper = _compute_quartile_yerr(np.array([3.0]), [2.0], [6.0])
    assert lower == pytest.approx([1.0])
    assert upper == pytest.approx([3.0])

    # Symmetric sample [2, 3, 4, 5, 6] -> Q1=3, median=4, Q3=5 => lower=1, upper=1
    sym_lo, sym_hi = _compute_quartile_yerr(np.array([4.0]), [3.0], [5.0])
    assert sym_lo == pytest.approx([1.0])
    assert sym_hi == pytest.approx([1.0])

    # Zero-IQR sample -> lower=0, upper=0
    zero_lo, zero_hi = _compute_quartile_yerr(np.array([4.0]), [4.0], [4.0])
    assert zero_lo == pytest.approx([0.0])
    assert zero_hi == pytest.approx([0.0])

    # Zero Q1 on log axis -> omit lower bar instead of fabricating a positive substitute
    q0_lo, q0_hi = _compute_quartile_yerr(np.array([2.0]), [0.0], [5.0])
    assert q0_lo == pytest.approx([0.0])
    assert q0_hi == pytest.approx([3.0])

    fig, ax = plt.subplots()
    try:
        _plot_panel(
            ax,
            ns=[64, 256],
            ys=[3.0, 12.0],
            q25s=[2.0, 9.0],
            q75s=[6.0, 20.0],
            fit=None,
            ylabel="Median runtime (s)",
            title="Test",
            color="#1769aa",
        )
        _, labels = ax.get_legend_handles_labels()
        assert "Median" in labels
        assert all("5 seeds" not in label for label in labels)
        ymin, ymax = ax.get_ylim()
        assert ymin < 2.0
        assert ymax > 20.0
    finally:
        plt.close(fig)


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
