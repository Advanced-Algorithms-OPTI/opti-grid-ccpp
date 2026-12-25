import csv

import numpy as np
import pytest
import yaml

from experiments import benchmarks, e4b_wavefront as e4b


@pytest.fixture(scope="module")
def bench(tmp_path_factory):
    path = tmp_path_factory.mktemp("cfg") / "benchmarks.yaml"
    path.write_text(yaml.safe_dump({
        "version": 1,
        "seeds": {"tuning": list(range(1, 11)), "report": list(range(101, 131))},
        "outputs": [64, 128, 256],
        "families": [{"name": "random", "kind": "random", "density": 0.2}],
    }), encoding="utf-8")
    return benchmarks.load(path)


@pytest.fixture(scope="module")
def rows(bench):
    return e4b.run_all(bench, "report", outputs=[64], max_seeds=6)


def test_every_combination_runs_once_per_instance_in_a_fixed_order(rows):
    assert len(rows) == 6 * 3 * 2 * 2
    first = [(r["tie_break"], r["goal"], r["policy"]) for r in rows[:12]]
    assert first == [(t, g, p) for t in e4b.TIE_BREAKS for g in e4b.GOALS for p in e4b.POLICIES]
    assert [r["seed"] for r in rows[::12]] == list(range(101, 107))


def test_all_runs_are_valid_and_policy_b_covers_everything(rows):
    assert all(r["valid"] and not r.get("error") for r in rows)
    assert all(r["coverage"] == 1.0 for r in rows if r["policy"] == "B")
    assert all(r["overlap"] == 0.0 for r in rows if r["policy"] == "A")


def test_k_and_runtime_are_recorded_for_every_run(rows):
    assert all(isinstance(r["k"], int) and r["k"] >= 1 for r in rows if r["policy"] == "A")
    assert all(isinstance(r["k"], int) and r["k"] >= 0 for r in rows)
    assert all(r["runtime_s"] > 0 for r in rows)


def test_same_seed_gives_the_same_rows(bench, rows):
    again = e4b.run_all(bench, "report", outputs=[64], max_seeds=6)
    strip = lambda rs: [{k: v for k, v in r.items() if k != "runtime_s"} for r in rs]
    assert strip(rows) == strip(again)


def test_paired_tests_compare_a_with_b_on_the_same_instances(rows):
    tests = e4b.paired_tests(rows)
    assert len(tests) == 6 * len(e4b.METRICS)  # tie_break x goal x metrics, one family and output
    cov = next(t for t in tests if t["metric"] == "coverage" and t["tie_break"] == "fixed" and t["goal"] == "farthest")
    assert cov["n_pairs"] == 6
    assert cov["median_A"] < cov["median_B"] == 1.0
    assert cov["median_diff_A_minus_B"] < 0
    for t in tests:
        if t["p_value"] is not None:
            assert 0.0 <= t["p_value"] <= t["p_holm"] <= 1.0


def test_invalid_and_failed_runs_are_counted_not_compared():
    base = {"family": "f", "output": 64, "tie_break": "fixed", "goal": "start"}
    good = lambda seed, policy, value: {**base, "seed": seed, "policy": policy, "valid": True, "coverage": value,
                                        "overlap": value, "turns": value, "length": value, "k": value}
    rows = [good(1, "A", 0.0), good(1, "B", 1.0), good(2, "A", 0.5), good(2, "B", 1.0),
            {**base, "seed": 3, "policy": "A", "valid": False},
            good(3, "B", 1.0),
            {**base, "seed": 4, "policy": "A", "error": "ValueError: boom"}, good(4, "B", 1.0)]
    cov = next(t for t in e4b.paired_tests(rows) if t["metric"] == "coverage")
    assert (cov["n_pairs"], cov["n_invalid"], cov["n_error"]) == (2, 1, 1)


def test_all_equal_pairs_have_no_p_value_instead_of_crashing():
    base = {"family": "f", "output": 64, "tie_break": "fixed", "goal": "start", "valid": True,
            "coverage": 1.0, "overlap": 0.0, "turns": 3, "length": 9, "k": 0}
    rows = [{**base, "seed": s, "policy": p} for s in (1, 2, 3) for p in ("A", "B")]
    tests = e4b.paired_tests(rows)
    assert all(t["p_value"] is None and t["p_holm"] is None for t in tests)
    assert all(t["median_diff_A_minus_B"] == 0 for t in tests)


def test_holm_matches_the_textbook_example():
    # Sorted: .005*4=.02, .01*3=.03, .03*2=.06, .04*1=.04 -> running max .06
    assert e4b.holm([0.01, 0.04, 0.03, None, 0.005]) == pytest.approx([0.03, 0.06, 0.06, None, 0.02])


def test_csv_files_have_the_declared_columns(tmp_path, rows):
    e4b.write_csv(tmp_path / "runs.csv", e4b.RUN_COLUMNS, rows)
    e4b.write_csv(tmp_path / "tests.csv", e4b.TEST_COLUMNS, e4b.paired_tests(rows))
    with (tmp_path / "runs.csv").open() as handle:
        assert next(csv.reader(handle)) == list(e4b.RUN_COLUMNS)
    with (tmp_path / "tests.csv").open() as handle:
        assert next(csv.reader(handle)) == list(e4b.TEST_COLUMNS)


def test_variant_tests_only_compare_policy_b_and_cover_every_variant_pair(rows):
    tests = e4b.variant_tests(rows)
    metrics = len(e4b.B_METRICS)
    # 3 tie-break pairs x 2 goals, plus the goal comparison under each of 3 tie-breaks
    assert len(tests) == (3 * 2 + 3) * metrics
    assert all(row["n_pairs"] == 6 for row in tests)
    assert {row["factor"] for row in tests} == {"tie_break", "goal"}


def test_variant_test_is_the_wilcoxon_of_two_b_variants(rows):
    from scipy import stats
    by_key = {(r["seed"], r["tie_break"], r["goal"]): r for r in rows if r["policy"] == "B"}
    seeds = sorted({r["seed"] for r in rows})
    left = [float(by_key[(s, "fixed", "farthest")]["overlap"]) for s in seeds]
    right = [float(by_key[(s, "random", "farthest")]["overlap"]) for s in seeds]
    expected = stats.wilcoxon(left, right, zero_method="wilcox").pvalue
    row = next(r for r in e4b.variant_tests(rows) if (r["level_a"], r["level_b"], r["metric"], r["fixed_other"])
               == ("fixed", "random", "overlap", "goal=farthest"))
    assert row["p_value"] == pytest.approx(expected)
    assert row["p_holm"] >= row["p_value"]


def test_variant_csv_has_the_declared_columns(tmp_path, rows):
    e4b.write_csv(tmp_path / "v.csv", e4b.VARIANT_COLUMNS, e4b.variant_tests(rows))
    with (tmp_path / "v.csv").open() as handle:
        assert next(csv.reader(handle)) == list(e4b.VARIANT_COLUMNS)


class _SlowCopyGrid(np.ndarray):
    """A grid whose ``copy`` costs 2 s on the fake clock, to show it is not timed."""

    clock = None

    def copy(self, order="C"):
        self.clock[0] += 2.0
        return np.asarray(self).copy(order)


def test_b_metrics_report_right_angle_turns_only():
    base = {"family": "f", "output": 64, "tie_break": "fixed", "goal": "start", "policy": "B", "valid": True,
            "coverage": 1.0, "overlap": 0.0, "length": 9, "k": 0, "turns90": 3}
    rows = [{**base, "seed": s, "tie_break": tie, "turns180": extra, "turns": 3 + extra}
            for s in (1, 2, 3) for tie, extra in (("fixed", 0), ("keep_heading", 5))]
    row = next(r for r in e4b.variant_tests(rows) if (r["level_a"], r["level_b"], r["metric"], r["fixed_other"])
               == ("fixed", "keep_heading", "turns90", "goal=start"))
    assert row["median_diff_a_minus_b"] == 0


def test_equal_count_differences_stay_tied_after_float_division():
    cells = 666
    a_len, b_len = [700, 711, 722, 690, 705, 733], [697, 714, 719, 694, 700, 739]
    base = {"valid": True, "coverage": 1.0, "turns": 0, "turns90": 0, "k": 0}
    pairs = [({**base, "length": x, "overlap": (x - cells + 1) / cells},
              {**base, "length": y, "overlap": (y - cells + 1) / cells}) for x, y in zip(a_len, b_len)]
    overlap, length = e4b._test_metric(pairs, "overlap"), e4b._test_metric(pairs, "length")
    assert (overlap["statistic"], overlap["p_value"]) == (length["statistic"], length["p_value"])


def test_a_seed_without_a_free_cell_gives_error_rows_and_the_batch_goes_on(tmp_path):
    path = tmp_path / "dense.yaml"
    path.write_text(yaml.safe_dump({
        "version": 1,
        "seeds": {"tuning": list(range(1, 11)), "report": list(range(2001, 2031))},
        "outputs": [32, 64, 128],
        "families": [{"name": "dense", "kind": "random", "density": 0.999}],
    }), encoding="utf-8")
    result = e4b.run_all(benchmarks.load(path), "report", outputs=[32], max_seeds=5)
    assert len(result) == 60
    assert [r["seed"] for r in result[::12]] == [2001, 2002, 2003, 2004, 2005]
    assert sum(1 for r in result if r.get("error")) == 36


def test_runtime_does_not_include_copying_the_grid(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(e4b.time, "perf_counter", lambda: clock[0])
    grid = np.ones((3, 3), dtype=bool).view(_SlowCopyGrid)
    grid.clock = clock
    instance = benchmarks.Instance("f", 3, 1, grid, (0, 0))
    assert e4b._run_once(instance, "fixed", "start", "B")["runtime_s"] == 0.0


def test_csv_floats_read_back_exactly():
    assert float(e4b._cell(17 / 666)) == 17 / 666
    assert float(e4b._cell(0.0)) == 0.0 and e4b._cell(None) == ""
