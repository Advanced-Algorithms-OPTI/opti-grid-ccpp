"""Read configs/benchmarks.yaml and expand it into instances.

An instance is ``(family, output side, seed)``. File maps are fixed, so the seed
only moves the start cell and the planner's randomness; random maps use the seed
as the map seed too. Check the set with::

    python -m experiments.benchmarks --check [--build]
"""

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import yaml

from src.grid import downsample, load_movingai, random_obstacles, sample_start
from src.grid.maps import component_mask

ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "benchmarks.yaml"
SPLITS = ("tuning", "report")
MIN_REPORT_SEEDS = 30
MIN_OUTPUTS = 3
VALID_OUTPUTS = (32, 64, 128, 256)


@dataclass(frozen=True)
class Level:
    """One output size of a file family: a map file and the downsample factor applied to it."""

    output: int
    path: Path
    factor: int


@dataclass(frozen=True)
class Family:
    name: str
    kind: str
    density: float | None = None
    levels: tuple[Level, ...] = ()

    def level(self, output: int) -> Level:
        return next(level for level in self.levels if level.output == output)


@dataclass(frozen=True)
class Instance:
    family: str
    output: int
    seed: int
    grid: np.ndarray
    start: tuple[int, int]


@dataclass(frozen=True)
class Benchmarks:
    families: tuple[Family, ...]
    outputs: tuple[int, ...]
    seeds: dict[str, tuple[int, ...]]

    def outputs_of(self, family: Family) -> tuple[int, ...]:
        return tuple(level.output for level in family.levels) if family.kind == "file" else self.outputs

    def configs(self) -> list[tuple[Family, int]]:
        return [(family, output) for family in self.families for output in self.outputs_of(family)]

    def count(self, split: str) -> int:
        return len(self.configs()) * len(self.seeds[split])

    def instances(self, split: str) -> Iterator[Instance]:
        """Yield every instance of ``split`` in file order: family, output, then seed."""
        for family, output in self.configs():
            for seed in self.seeds[split]:
                yield make_instance(family, output, seed)

    def runner_maps(self) -> list[dict]:
        """``maps:`` entries for ``src.runner`` configs. ``seeds:`` is ``self.seeds[split]``.

        The runner CSV has no column for the grid side, so the side goes into ``family``
        (``maze-32``, ``random20-64``); otherwise rows of different sizes share one
        ``(family, resolution, seed)`` key and cannot be paired.
        """
        maps = []
        for family, output in self.configs():
            if family.kind == "file":
                level = family.level(output)
                maps.append({"family": f"{family.name}-{output}", "kind": "file", "path": _relative(level.path),
                             "resolution": level.factor})
            else:
                maps.append({"family": f"{family.name}-{output}", "kind": "random", "height": output, "width": output,
                             "density": family.density, "resolution": 1})
        return maps


def load(path: Path = CONFIG_PATH) -> Benchmarks:
    """Parse and validate the YAML. Raises ``ValueError`` with the first problem found."""
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("benchmarks file must be a YAML mapping")
    seeds = _parse_seeds(raw.get("seeds"))
    outputs = _parse_outputs(raw.get("outputs"))
    families = tuple(_parse_family(item) for item in _require_list(raw, "families"))
    names = [family.name for family in families]
    if len(set(names)) != len(names):
        raise ValueError("family names must be unique")
    bench = Benchmarks(families, outputs, seeds)
    sizes = {output for _, output in bench.configs()}
    if len(sizes) < MIN_OUTPUTS:
        raise ValueError(f"the set needs at least {MIN_OUTPUTS} distinct output sizes, got {sorted(sizes)}")
    return bench


def make_instance(family: Family, output: int, seed: int) -> Instance:
    """Build one instance. Raises ``ValueError`` when the map has no free cell."""
    if family.kind == "file":
        level = family.level(output)
        grid = load_movingai(level.path)
        grid = downsample(grid, level.factor) if level.factor > 1 else grid
    else:
        grid = random_obstacles(output, output, family.density, seed)
    if grid.shape != (output, output):
        raise ValueError(f"{family.name}: expected {(output, output)}, got {grid.shape}")
    return Instance(family.name, output, seed, grid, sample_start(grid, seed))


def _parse_seeds(raw) -> dict[str, tuple[int, ...]]:
    if not isinstance(raw, dict) or set(raw) != set(SPLITS):
        raise ValueError(f"seeds must have exactly the keys {SPLITS}")
    seeds = {}
    for split in SPLITS:
        values = raw[split]
        if not isinstance(values, list) or not all(isinstance(v, int) and not isinstance(v, bool) for v in values):
            raise ValueError(f"seeds.{split} must be a list of integers")
        if len(set(values)) != len(values):
            raise ValueError(f"seeds.{split} has a repeated seed")
        seeds[split] = tuple(values)
    shared = set(seeds["tuning"]) & set(seeds["report"])
    if shared:
        raise ValueError(f"tuning and report share seeds: {sorted(shared)}")
    if len(seeds["report"]) < MIN_REPORT_SEEDS:
        raise ValueError(f"need at least {MIN_REPORT_SEEDS} report seeds, got {len(seeds['report'])}")
    return seeds


def _parse_outputs(raw) -> tuple[int, ...]:
    if not isinstance(raw, list) or not all(isinstance(v, int) for v in raw):
        raise ValueError("outputs must be a list of integers")
    if len(set(raw)) != len(raw) or not set(raw) <= set(VALID_OUTPUTS):
        raise ValueError(f"outputs must be distinct values from {VALID_OUTPUTS}")
    return tuple(raw)


def _parse_family(item) -> Family:
    if not isinstance(item, dict) or not isinstance(item.get("name"), str):
        raise ValueError("each family needs a name")
    name, kind = item["name"], item.get("kind")
    if kind == "random":
        density = item.get("density")
        if not isinstance(density, (int, float)) or not 0.0 <= density < 1.0:
            raise ValueError(f"{name}: density must be in [0, 1)")
        return Family(name, "random", density=float(density))
    if kind != "file":
        raise ValueError(f"{name}: kind must be 'file' or 'random'")
    raw_levels = item.get("levels")
    if not isinstance(raw_levels, list) or not raw_levels:
        raise ValueError(f"{name}: levels must be a non-empty list")
    levels = tuple(_parse_level(name, level) for level in raw_levels)
    if len({level.output for level in levels}) != len(levels):
        raise ValueError(f"{name}: repeated output size in levels")
    return Family(name, "file", levels=levels)


def _parse_level(name: str, raw) -> Level:
    output = raw.get("output") if isinstance(raw, dict) else None
    factor = raw.get("factor", 1) if isinstance(raw, dict) else None
    if output not in VALID_OUTPUTS or not isinstance(factor, int) or factor < 1:
        raise ValueError(f"{name}: each level needs output in {VALID_OUTPUTS} and an integer factor >= 1")
    if not isinstance(raw.get("path"), str):
        raise ValueError(f"{name}: each level needs a path")
    # Configs may be authored on either Windows or POSIX. Normalize both
    # separator styles before resolving against the repository root.
    relative_path = Path(raw["path"].replace("\\", "/"))
    return Level(output, ROOT / relative_path, factor)


def _require_list(raw: dict, key: str) -> list:
    value = raw.get(key)
    if not isinstance(value, list) or not value:
        raise ValueError(f"{key} must be a non-empty list")
    return value


def _relative(path: Path) -> str:
    return path.relative_to(ROOT).as_posix()


def check(benchmarks: Benchmarks, build: bool) -> list[str]:
    """Print the instance table and return a list of problems (empty means OK)."""
    paths = sorted({level.path for f in benchmarks.families for level in f.levels})
    problems = [f"missing map file: {_relative(path)}" for path in paths if not path.is_file()]
    print(f"{'family':8} {'output':>6} {'tuning':>6} {'report':>6}")
    for family, output in benchmarks.configs():
        counts = [len(benchmarks.seeds[split]) for split in SPLITS]
        print(f"{family.name:8} {output:>6} {counts[0]:>6} {counts[1]:>6}")
    print(f"total instances: tuning={benchmarks.count('tuning')} report={benchmarks.count('report')}")
    print("seeds shared between tuning and report: 0")
    if build and not problems:
        problems += _build_report(benchmarks)
    return problems


def _build_report(benchmarks: Benchmarks) -> list[str]:
    problems = []
    first_seed = benchmarks.seeds["report"][0]
    print(f"\n{'family':8} {'output':>6} {'free':>7} {'component':>9}   (report seed {first_seed})")
    for family, output in benchmarks.configs():
        try:
            instance = make_instance(family, output, first_seed)
        except ValueError as exc:
            problems.append(f"{family.name}/{output}: {exc}")
            continue
        size = int(component_mask(instance.grid, instance.start).sum())
        print(f"{family.name:8} {output:>6} {int(instance.grid.sum()):>7} {size:>9}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check configs/benchmarks.yaml.")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--check", action="store_true", help="print the instance table and validate")
    parser.add_argument("--build", action="store_true", help="also build one instance per configuration")
    args = parser.parse_args(argv)
    try:
        benchmarks = load(args.config)
    except (ValueError, OSError, yaml.YAMLError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    problems = check(benchmarks, args.build)
    for problem in problems:
        print(f"error: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
