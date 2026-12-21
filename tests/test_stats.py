import csv
import math
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import wilcoxon

from src.runner.run import COLUMNS as RUNNER_COLUMNS
from src.runner.run import run_config
from src.stats import (
    compare_pairs,
    holm_adjust,
    load_results,
    median_iqr,
    pair_by_instance,
    rank_biserial_paired,
    summarize_runs,
    wilcoxon_paired,
    write_tables,
)

ROOT = Path(__file__).resolve().parents[1]


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, object]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    return path


def _runner_row(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {col: "" for col in RUNNER_COLUMNS}
    base.update(
        {
            "algo": "stc",
            "family": "room",
            "resolution": 32,
            "seed": 0,
            "start": "0,0",
            "start_in_free_coarse": "true",
            "valid": "true",
            "coverage": 1.0,
            "length": 100,
            "turns90": 10,
            "turns180": 0,
            "overlap": 0.0,
            "runtime_s": 0.01,
            "peak_memory_bytes": 1024,
            "timeout": "false",
            "error": "",
        }
    )
    base.update(overrides)
    return base


def test_synthetic_30_row_csv_known_medians_and_iqr(tmp_path: Path):
    """Issue #16 acceptance: 30-row synthetic CSV with two known numeric columns."""
    fieldnames = ["algo", "map", "resolution", "seed", "valid", "timeout", "error", "length", "turns90"]
    rows: list[dict[str, object]] = []
    # 15 seeds x 2 algos = 30 rows
    # algo_a: length = [10, 12, ..., 38] -> median = 24, q25 = 17, q75 = 31, iqr = 14
    #         turns90 = [1, 2, ..., 15] -> median = 8, q25 = 4.5, q75 = 11.5, iqr = 7
    # algo_b: length = [15, 17, ..., 43] -> median = 29, q25 = 22, q75 = 36, iqr = 14
    #         turns90 = [2, 4, ..., 30] -> median = 16, q25 = 9, q75 = 23, iqr = 14
    for seed in range(15):
        rows.append(
            {
                "algo": "algo_a",
                "map": "room",
                "resolution": 32,
                "seed": seed,
                "valid": "true",
                "timeout": "false",
                "error": "",
                "length": 10 + 2 * seed,
                "turns90": 1 + seed,
            }
        )
        rows.append(
            {
                "algo": "algo_b",
                "map": "room",
                "resolution": 32,
                "seed": seed,
                "valid": "true",
                "timeout": "false",
                "error": "",
                "length": 15 + 2 * seed,
                "turns90": 2 * (1 + seed),
            }
        )

    csv_path = _write_csv(tmp_path / "synthetic_30.csv", fieldnames, rows)
    loaded = load_results(csv_path)
    assert len(loaded) == 30

    summary = summarize_runs(loaded)
    by_key = {(r.algo, r.metric): r for r in summary}

    assert set(by_key.keys()) == {
        ("algo_a", "length"),
        ("algo_a", "turns90"),
        ("algo_b", "length"),
        ("algo_b", "turns90"),
    }
    assert by_key[("algo_a", "length")].n == 15
    assert by_key[("algo_a", "length")].median == pytest.approx(24.0)
    assert by_key[("algo_a", "length")].iqr == pytest.approx(14.0)
    assert by_key[("algo_a", "turns90")].median == pytest.approx(8.0)
    assert by_key[("algo_a", "turns90")].iqr == pytest.approx(7.0)
    assert by_key[("algo_b", "length")].median == pytest.approx(29.0)
    assert by_key[("algo_b", "length")].iqr == pytest.approx(14.0)
    assert by_key[("algo_b", "turns90")].median == pytest.approx(16.0)
    assert by_key[("algo_b", "turns90")].iqr == pytest.approx(14.0)

    pairwise = compare_pairs(loaded)
    assert len(pairwise) == 2
    for row in pairwise:
        assert row.n_instances == 15
        assert row.n_paired == 15
        assert row.n_excluded == 0
        assert row.rank_biserial == pytest.approx(-1.0)
        assert row.p_value is not None and row.p_value < 0.001
        assert row.p_holm == pytest.approx(row.p_value)  # 1 pair in each (config, metric) family
        assert row.significant is True


def test_refuses_unpairable_instance_ids():
    """Issue #16 acceptance: reject samples that cannot be paired by instance ID."""
    # 1. Disjoint seeds
    disjoint_rows = [
        _runner_row(algo="stc", seed=s, length=10 + s) for s in range(5)
    ] + [
        _runner_row(algo="bastar", seed=s, length=12 + s) for s in range(5, 10)
    ]
    with pytest.raises(ValueError, match="cannot be paired"):
        compare_pairs(disjoint_rows, metrics=["length"])

    # 2. Missing one instance in algo_b
    missing_rows = [
        _runner_row(algo="stc", seed=s, length=10 + s) for s in range(5)
    ] + [
        _runner_row(algo="bastar", seed=s, length=12 + s) for s in range(4)
    ]
    with pytest.raises(ValueError, match="cannot be paired"):
        compare_pairs(missing_rows, metrics=["length"])

    # 3. Different map families
    diff_map_rows = [
        _runner_row(algo="stc", family="room", seed=s, length=10 + s) for s in range(5)
    ] + [
        _runner_row(algo="bastar", family="maze", seed=s, length=12 + s) for s in range(5)
    ]
    with pytest.raises(ValueError, match="cannot be paired"):
        compare_pairs(diff_map_rows, metrics=["length"])

    # 4. Duplicate instance ID for one algo
    dup_rows = [
        _runner_row(algo="stc", seed=0, length=10),
        _runner_row(algo="stc", seed=0, length=11),
        _runner_row(algo="bastar", seed=0, length=12),
    ]
    with pytest.raises(ValueError, match="duplicate instance id"):
        compare_pairs(dup_rows, metrics=["length"])

    # 5. Missing instance ID column
    no_seed_rows = [
        {"algo": "stc", "family": "room", "resolution": "32", "length": "10"},
        {"algo": "bastar", "family": "room", "resolution": "32", "length": "12"},
    ]
    with pytest.raises(ValueError, match="missing instance id column"):
        compare_pairs(no_seed_rows, metrics=["length"])

    # 6. Mismatched start cell for same (family, resolution, seed)
    bad_start_rows = [
        _runner_row(algo="stc", seed=0, start="0,0", length=10),
        _runner_row(algo="bastar", seed=0, start="1,1", length=12),
    ]
    with pytest.raises(ValueError, match="mismatched start cell"):
        compare_pairs(bad_start_rows, metrics=["length"])

    # 7. Direct pair_by_instance and wilcoxon_paired refusal
    with pytest.raises(ValueError, match="instance IDs do not match"):
        pair_by_instance({("room", 32, 0): 1.0}, {("room", 32, 1): 2.0})
    with pytest.raises(ValueError, match="instance IDs do not match"):
        wilcoxon_paired({("room", 32, 0): 1.0, ("room", 32, 1): 2.0}, {("room", 32, 0): 1.5})
    with pytest.raises(ValueError, match="empty sample sets"):
        pair_by_instance({}, {})


def test_wilcoxon_matches_scipy_and_is_order_invariant():
    seeds = list(range(12))
    vals_a = [10.0, 14.0, 12.0, 19.0, 15.0, 22.0, 18.0, 25.0, 20.0, 30.0, 24.0, 28.0]
    vals_b = [12.0, 13.0, 15.0, 23.0, 18.0, 26.0, 18.0, 31.0, 24.0, 36.0, 29.0, 35.0]

    expected = wilcoxon(vals_a, vals_b, zero_method="wilcox", alternative="two-sided")

    rows = [
        _runner_row(algo="stc", seed=s, length=a) for s, a in zip(seeds, vals_a)
    ] + [
        _runner_row(algo="bastar", seed=s, length=b) for s, b in zip(seeds, vals_b)
    ]
    # Reverse algo_b row order to prove pairing uses instance ID, not row order.
    shuffled = rows[:12] + list(reversed(rows[12:]))

    res_ordered = compare_pairs(rows, metrics=["length"])[0]
    res_shuffled = compare_pairs(shuffled, metrics=["length"])[0]

    assert res_ordered.statistic == pytest.approx(float(expected.statistic))
    assert res_ordered.p_value == pytest.approx(float(expected.pvalue))
    assert res_shuffled.statistic == pytest.approx(res_ordered.statistic)
    assert res_shuffled.p_value == pytest.approx(res_ordered.p_value)
    assert res_shuffled.rank_biserial == pytest.approx(res_ordered.rank_biserial)
    assert -1.0 <= res_ordered.rank_biserial <= 1.0


def test_wilcoxon_all_zero_differences_has_no_warning():
    samples_a = {("room", 32, i): float(i + 1) for i in range(8)}
    samples_b = {("room", 32, i): float(i + 1) for i in range(8)}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = wilcoxon_paired(samples_a, samples_b)
    assert caught == []
    assert res["statistic"] == 0.0
    assert res["p_value"] == 1.0
    assert res["rank_biserial"] == 0.0
    assert res["median_diff"] == 0.0


def test_rank_biserial_signs_and_bounds():
    assert rank_biserial_paired([5, 6, 7, 8], [1, 2, 3, 4]) == pytest.approx(1.0)
    assert rank_biserial_paired([1, 2, 3, 4], [5, 6, 7, 8]) == pytest.approx(-1.0)
    assert rank_biserial_paired([1, 2, 3, 4], [1, 2, 3, 4]) == pytest.approx(0.0)
    assert rank_biserial_paired([2, 1, 4, 3], [1, 2, 3, 4]) == pytest.approx(0.0)


def test_holm_adjust_values_and_scopes():
    # Sorted: 0.01 (*4=0.04), 0.03 (*3=0.09), 0.04 (*2=0.08 -> cummax 0.09), 0.20 (*1=0.20)
    adjusted = holm_adjust([0.01, 0.04, 0.03, 0.20])
    assert adjusted == pytest.approx([0.04, 0.09, 0.09, 0.20])

    # None entries stay None and are excluded from family size m
    adjusted_with_none = holm_adjust([0.02, None, 0.04])
    assert adjusted_with_none[0] == pytest.approx(0.04)
    assert adjusted_with_none[1] is None
    assert adjusted_with_none[2] == pytest.approx(0.04)

    with pytest.raises(ValueError):
        holm_adjust([-0.01, 0.5])
    with pytest.raises(ValueError):
        holm_adjust([1.1, 0.5])
    with pytest.raises(ValueError):
        holm_adjust([math.nan, 0.5])

    # 3 algos x 2 configs x 2 metrics => 3 pairs per (config, metric)
    rows: list[dict[str, object]] = []
    for fam in ("room", "maze"):
        for seed in range(10):
            rows.append(_runner_row(algo="stc", family=fam, seed=seed, length=10 + seed, turns90=5 + seed))
            rows.append(_runner_row(algo="wavefront", family=fam, seed=seed, length=15 + seed, turns90=8 + seed))
            rows.append(_runner_row(algo="bastar", family=fam, seed=seed, length=20 + seed, turns90=12 + seed))

    per_cm = compare_pairs(rows, metrics=["length", "turns90"], holm_scope="per_config_metric")
    per_m = compare_pairs(rows, metrics=["length", "turns90"], holm_scope="per_metric")
    all_scope = compare_pairs(rows, metrics=["length", "turns90"], holm_scope="all")

    assert len(per_cm) == 12
    assert all(r.holm_family_size == 3 for r in per_cm)
    assert all(r.holm_family_size == 6 for r in per_m)
    assert all(r.holm_family_size == 12 for r in all_scope)


def test_excludes_invalid_error_timeout_and_preserves_zero_vs_blank():
    rows = [
        # Seed 0..3: normal valid runs for both algos, with turns180=0 and blank nodes
        *[_runner_row(algo="stc", seed=s, length=10 + s, turns180=0, nodes="") for s in range(4)],
        *[_runner_row(algo="bastar", seed=s, length=20 + s, turns180=0, nodes=50 + s) for s in range(4)],
        # Seed 4: stc returns invalid path with bogus length=9999; bastar valid
        _runner_row(algo="stc", seed=4, valid="false", length=9999, turns180=99, nodes=""),
        _runner_row(algo="bastar", seed=4, valid="true", length=24, turns180=0, nodes=54),
        # Seed 5: stc times out with runtime_s=30.0; bastar valid
        _runner_row(algo="stc", seed=5, valid="", timeout="true", error="timeout", length="", runtime_s=30.0, nodes=""),
        _runner_row(algo="bastar", seed=5, valid="true", length=25, turns180=0, nodes=55),
        # Seed 6: stc crashes with non-timeout error; bastar valid
        _runner_row(algo="stc", seed=6, valid="", timeout="false", error="RuntimeError: boom", length="", runtime_s=0.1, nodes=""),
        _runner_row(algo="bastar", seed=6, valid="true", length=26, turns180=0, nodes=56),
    ]

    summary = summarize_runs(rows, metrics=["length", "turns180", "nodes"])
    by_key = {(r.algo, r.metric): r for r in summary}

    stc_len = by_key[("stc", "length")]
    assert stc_len.n_total == 7
    assert stc_len.n_valid == 4
    assert stc_len.n_invalid == 1
    assert stc_len.n_error == 1
    assert stc_len.n_timeout == 1
    assert stc_len.n == 4
    assert stc_len.median == pytest.approx(11.5)  # [10, 11, 12, 13], bogus 9999 excluded

    stc_t180 = by_key[("stc", "turns180")]
    assert stc_t180.n == 4
    assert stc_t180.median == pytest.approx(0.0)  # zero preserved

    stc_nodes = by_key[("stc", "nodes")]
    assert stc_nodes.n == 0
    assert stc_nodes.median is None  # blank stays None

    pairwise = compare_pairs(rows, metrics=["length", "nodes"])
    pair_by_metric = {r.metric: r for r in pairwise}

    len_pair = pair_by_metric["length"]
    assert len_pair.n_instances == 7
    assert len_pair.n_paired == 4
    assert len_pair.n_excluded == 3
    assert len_pair.median_a == pytest.approx(11.5)
    assert len_pair.median_b == pytest.approx(21.5)

    nodes_pair = pair_by_metric["nodes"]
    assert nodes_pair.n_instances == 7
    assert nodes_pair.n_paired == 0
    assert nodes_pair.n_excluded == 7
    assert nodes_pair.p_value is None
    assert nodes_pair.p_holm is None
    assert nodes_pair.significant is None


def test_make_tables_cli_and_end_to_end_with_runner(tmp_path: Path):
    # Generate a real runner CSV with two algos and 6 seeds
    config = tmp_path / "exp.yaml"
    config.write_text(
        """
timeout_s: 30
seeds: [0, 1, 2, 3, 4, 5]
algos:
  - name: stub
  - name: counted
    entry: src.runner.stub:plan_counted
maps:
  - family: random
    kind: random
    height: 8
    width: 8
    density: 0.0
    resolution: 8
    map_seed: 0
""".strip()
        + "\n",
        encoding="utf-8",
    )
    runner_csv = run_config(config, output=tmp_path / "runner.csv")

    out_dir = tmp_path / "tables"
    proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "make_tables.py"),
            "--input",
            str(runner_csv),
            "--output-dir",
            str(out_dir),
            "--format",
            "both",
            "--metrics",
            "coverage",
            "length",
            "nodes",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (out_dir / "summary.csv").is_file()
    assert (out_dir / "pairwise.csv").is_file()
    assert (out_dir / "summary.md").is_file()
    assert (out_dir / "pairwise.md").is_file()

    summary_rows = load_results(out_dir / "summary.csv")
    assert len(summary_rows) == 6  # 2 algos x 3 metrics
    stub_nodes = next(r for r in summary_rows if r["algo"] == "stub" and r["metric"] == "nodes")
    counted_nodes = next(r for r in summary_rows if r["algo"] == "counted" and r["metric"] == "nodes")
    assert stub_nodes["median"] == ""
    assert float(counted_nodes["median"]) == pytest.approx(4.0)

    pairwise_rows = load_results(out_dir / "pairwise.csv")
    assert len(pairwise_rows) == 3
    cov_row = next(r for r in pairwise_rows if r["metric"] == "coverage")
    assert cov_row["n_paired"] == "6"
    assert float(cov_row["p_value"]) == pytest.approx(1.0)  # stub and counted produce identical paths

    md_text = (out_dir / "pairwise.md").read_text(encoding="utf-8")
    assert "| family | resolution | metric | algo_a | algo_b |" in md_text

    # CLI exits with code 2 when instance IDs cannot be paired
    bad_csv = _write_csv(
        tmp_path / "bad.csv",
        ["algo", "family", "resolution", "seed", "length"],
        [
            {"algo": "a", "family": "room", "resolution": 32, "seed": 0, "length": 10},
            {"algo": "b", "family": "room", "resolution": 32, "seed": 1, "length": 12},
        ],
    )
    bad_proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "make_tables.py"),
            "--input",
            str(bad_csv),
            "--output-dir",
            str(tmp_path / "bad_out"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_proc.returncode == 2
    assert "error:" in bad_proc.stderr


def test_median_iqr_empty_and_non_finite():
    assert median_iqr([]) == (None, None, None, None)
    with pytest.raises(ValueError):
        median_iqr([1.0, math.nan])
    med, q25, q75, iqr = median_iqr([1.0, 2.0, 3.0, 4.0, 5.0])
    assert (med, q25, q75, iqr) == pytest.approx((3.0, 2.0, 4.0, 2.0))


def test_write_tables_format_options(tmp_path: Path):
    csv_path = _write_csv(
        tmp_path / "in.csv",
        ["algo", "family", "resolution", "seed", "length"],
        [
            {"algo": "a", "family": "room", "resolution": 32, "seed": 0, "length": 10},
            {"algo": "b", "family": "room", "resolution": 32, "seed": 0, "length": 12},
        ],
    )
    csv_only = write_tables(csv_path, tmp_path / "csv_only", fmt="csv", prefix="e1_")
    assert set(csv_only.keys()) == {"summary_csv", "pairwise_csv"}
    assert (tmp_path / "csv_only" / "e1_summary.csv").is_file()
    assert not (tmp_path / "csv_only" / "e1_summary.md").exists()

    md_only = write_tables(csv_path, tmp_path / "md_only", fmt="markdown", prefix="e1_")
    assert set(md_only.keys()) == {"summary_md", "pairwise_md"}
    assert (tmp_path / "md_only" / "e1_pairwise.md").is_file()
    assert not (tmp_path / "md_only" / "e1_pairwise.csv").exists()
