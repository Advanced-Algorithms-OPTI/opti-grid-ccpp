import numpy as np
import yaml

from experiments import benchmarks, profile_wavefront as prof


def tiny_bench(tmp_path):
    path = tmp_path / "benchmarks.yaml"
    path.write_text(yaml.safe_dump({
        "version": 1,
        "seeds": {"tuning": [1, 2, 3], "report": list(range(100, 130))},
        "outputs": [64, 128, 256],
        "families": [{"name": "random", "kind": "random", "density": 0.2}],
    }), encoding="utf-8")
    return benchmarks.load(path)


def test_profile_splits_time_and_separates_the_two_policies(tmp_path):
    rows = prof.profile(tiny_bench(tmp_path), [64], repeats=2, families=("random",))
    assert len(rows) == 4  # 2 policies x 2 repeats
    for row in rows:
        assert row["field_time_s"] > 0
        assert row["total_time_s"] >= row["field_time_s"] + row["escape_time_s"]
    policy_a = [r for r in rows if r["policy"] == "A"]
    policy_b = [r for r in rows if r["policy"] == "B"]
    assert all(r["escape_time_s"] == 0.0 and r["k"] == 1 for r in policy_a)
    assert all(r["coverage"] == 1.0 and r["k"] > 1 for r in policy_b)


def test_profile_uses_only_tuning_seeds_and_keeps_the_biggest_component(tmp_path):
    bench = tiny_bench(tmp_path)
    rows = prof.profile(bench, [64], repeats=1, families=("random",))
    assert {r["seed"] for r in rows} <= set(bench.seeds["tuning"])
    assert len({r["seed"] for r in rows}) == 1


def test_summary_is_a_markdown_table_with_one_line_per_group(tmp_path):
    rows = prof.profile(tiny_bench(tmp_path), [64], repeats=2, families=("random",))
    lines = prof.summarize(rows).splitlines()
    assert lines[0].startswith("| family") and lines[1].startswith("|---")
    assert len(lines) == 2 + 2


class _SlowCopyGrid(np.ndarray):
    clock = None

    def copy(self, order="C"):
        self.clock[0] += 2.0
        return np.asarray(self).copy(order)


def test_total_time_does_not_include_copying_the_grid(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(prof.time, "perf_counter", lambda: clock[0])
    grid = np.ones((3, 3), dtype=bool).view(_SlowCopyGrid)
    grid.clock = clock
    instance = benchmarks.Instance("f", 3, 1, grid, (0, 0))
    assert prof._profile_once(instance, "B", 0)["total_time_s"] == 0.0
