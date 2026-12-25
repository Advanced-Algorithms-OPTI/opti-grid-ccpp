import numpy as np
import pytest
import yaml

from experiments import benchmarks
from src.runner.run import _parse_maps

TUNING = list(range(1, 11))
REPORT = list(range(101, 131))


def write_config(tmp_path, **overrides):
    config = {
        "version": 1,
        "seeds": {"tuning": TUNING, "report": REPORT},
        "outputs": [64, 128, 256],
        "families": [{"name": "random", "kind": "random", "density": 0.2}],
    }
    config.update(overrides)
    path = tmp_path / "benchmarks.yaml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return path


def test_repository_config_has_thirty_report_instances_for_every_configuration():
    loaded = benchmarks.load()
    assert len(loaded.seeds["report"]) >= 30
    assert len(loaded.seeds["tuning"]) == 10
    assert not set(loaded.seeds["tuning"]) & set(loaded.seeds["report"])
    assert len(loaded.outputs) >= 3
    names = {family.name for family in loaded.families}
    assert {"room", "maze", "random10", "random20", "random30"} <= names
    assert loaded.count("report") == len(loaded.configs()) * len(loaded.seeds["report"])


def test_seeds_are_all_explicit_integers_in_the_file():
    raw = yaml.safe_load(benchmarks.CONFIG_PATH.read_text(encoding="utf-8"))
    for split in ("tuning", "report"):
        assert all(type(seed) is int for seed in raw["seeds"][split])


@pytest.mark.parametrize(
    "overrides,message",
    [
        ({"seeds": {"tuning": [1, 2], "report": list(range(2, 40))}}, "share seeds"),
        ({"seeds": {"tuning": TUNING, "report": list(range(101, 120))}}, "at least 30"),
        ({"seeds": {"tuning": TUNING, "report": REPORT + [101]}}, "repeated"),
        ({"seeds": {"tuning": TUNING}}, "exactly the keys"),
        ({"outputs": [64, 128]}, "at least 3"),
        ({"outputs": [64, 128, 200]}, "distinct values"),
        ({"families": [{"name": "x", "kind": "random", "density": 1.5}]}, "density"),
        ({"families": [{"name": "x", "kind": "file", "levels": []}]}, "levels"),
        ({"families": [{"name": "x", "kind": "file", "levels": [
            {"output": 64, "path": "a.map", "factor": 0}]}]}, "factor"),
        ({"families": [{"name": "x", "kind": "file", "levels": [
            {"output": 64, "path": "a.map"}, {"output": 64, "path": "b.map"}]}]}, "repeated output"),
        ({"families": [{"name": "x", "kind": "blob"}]}, "kind"),
        ({"families": [{"name": "a", "kind": "random", "density": 0.1}] * 2}, "unique"),
    ],
)
def test_bad_config_is_rejected_with_a_reason(tmp_path, overrides, message):
    with pytest.raises(ValueError, match=message):
        benchmarks.load(write_config(tmp_path, **overrides))


def test_random_instances_repeat_for_the_same_seed_and_differ_between_seeds(tmp_path):
    loaded = benchmarks.load(write_config(tmp_path))
    family = loaded.families[0]
    first = benchmarks.make_instance(family, 64, 101)
    again = benchmarks.make_instance(family, 64, 101)
    other = benchmarks.make_instance(family, 64, 102)
    assert (first.grid == again.grid).all() and first.start == again.start
    assert not (first.grid == other.grid).all()
    assert first.grid.shape == (64, 64) and first.grid[first.start]


def test_instances_are_listed_in_family_output_seed_order(tmp_path):
    loaded = benchmarks.load(write_config(tmp_path))
    produced = [(i.output, i.seed) for i in loaded.instances("tuning")]
    assert produced == [(output, seed) for output in (64, 128, 256) for seed in TUNING]
    assert len(list(loaded.instances("report"))) == loaded.count("report") == 90


def test_runner_accepts_the_random_maps_it_is_given(tmp_path):
    loaded = benchmarks.load(write_config(tmp_path))
    maps = loaded.runner_maps()
    assert [m["height"] for m in maps] == [64, 128, 256]
    assert len(_parse_maps(maps, tmp_path / "x.yaml")) == 3


def test_file_family_maps_to_the_downsample_factor(tmp_path):
    needed = [benchmarks.ROOT / "data" / "mapf" / name for name in ("room-32-32-4.map", "maze-128-128-10.map")]
    if not all(path.is_file() for path in needed):
        pytest.skip("MovingAI maps not downloaded; see docs/benchmarks.md")
    loaded = benchmarks.load()
    factors = {(m["family"], m["resolution"]) for m in loaded.runner_maps() if m["kind"] == "file"}
    assert ("maze-64", 2) in factors and ("maze-128", 1) in factors
    maze = next(f for f in loaded.families if f.name == "maze")
    native = benchmarks.make_instance(maze, 128, 2001)
    halved = benchmarks.make_instance(maze, 64, 2001)
    assert native.grid.shape == (128, 128) and halved.grid.shape == (64, 64)
    assert np.count_nonzero(halved.grid) > 0 and halved.grid[halved.start]


@pytest.mark.parametrize("map_path", ["data/not-there.map", r"data\not-there.map"])
def test_check_reports_a_missing_map_file(tmp_path, capsys, map_path):
    path = write_config(
        tmp_path,
        families=[{"name": "room", "kind": "file",
                   "levels": [{"output": 64, "path": map_path, "factor": 1}]},
                  {"name": "random", "kind": "random", "density": 0.2}],
    )
    problems = benchmarks.check(benchmarks.load(path), build=False)
    assert problems == ["missing map file: data/not-there.map"]


def test_runner_rows_of_different_sizes_never_share_an_instance_key():
    loaded = benchmarks.load()
    keys = [(m["family"], m["resolution"]) for m in loaded.runner_maps()]
    assert len(keys) == len(set(keys)) == len(loaded.configs())


def test_a_level_whose_grid_does_not_match_its_output_is_rejected():
    family = next(f for f in benchmarks.load().families if f.name == "maze")
    if not family.level(128).path.is_file():
        pytest.skip("MovingAI maps not downloaded; see docs/benchmarks.md")
    wrong = benchmarks.Family("maze", "file", levels=(benchmarks.Level(64, family.level(64).path, 1),))
    with pytest.raises(ValueError, match=r"expected \(64, 64\), got \(128, 128\)"):
        benchmarks.make_instance(wrong, 64, 2001)
    assert int(benchmarks.make_instance(family, 64, 2001).grid.sum()) == 3309
