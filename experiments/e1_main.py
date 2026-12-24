"""T32: run the five M1 planners on the report split of T12.

Wavefront uses its defaults (farthest, high, fixed, policy B).
One CSV row per instance and planner, with median planning time over five calls.
"""

import argparse
import csv
import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import yaml

from experiments import benchmarks
from src.grid import start_in_free_coarse
from src.runner import run as runner

ROOT = benchmarks.ROOT
REPEATS = 5


def report_instances(bench):
    """Keep failed instances in their configured positions for every planner."""
    for family, side in bench.configs():
        factor = family.level(side).factor if family.kind == "file" else 1
        label = f"{family.name}-{side}"
        for seed in bench.seeds["report"]:
            try:
                instance = benchmarks.make_instance(family, side, seed)
            except (OSError, ValueError) as exc:
                yield runner._Instance(label, factor, seed, None, None, None, f"{type(exc).__name__}: {exc}")
                continue
            grid, start = instance.grid, instance.start
            yield runner._Instance(label, factor, seed, grid, start, start_in_free_coarse(grid, start), "")


def _run_pair(pair, *, timeout_s, env):
    algo, instance = pair
    return runner._run_one(algo, instance, timeout_s, env, repeats=REPEATS)


def run(config: Path, output: Path, *, timeout_s: float = 90, jobs: int = 1):
    if jobs < 1 or timeout_s <= 0:
        raise ValueError("jobs and timeout must be positive")
    started = time.perf_counter()
    bench = benchmarks.load(config)
    smoke = yaml.safe_load((ROOT / "configs/smoke.yaml").read_text(encoding="utf-8"))
    algos = runner._parse_algos(smoke["algos"])
    instances = list(report_instances(bench))
    env = runner._environment()
    task = partial(_run_pair, timeout_s=timeout_s, env=env)
    pairs = ((algo, instance) for algo in algos for instance in instances)
    output.parent.mkdir(parents=True, exist_ok=True)
    # Ordered map keeps the runner's algo/map/seed order even with concurrent workers.
    with output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=runner.COLUMNS, lineterminator="\n")
        writer.writeheader()
        if jobs == 1:
            writer.writerows(map(task, pairs))
        else:
            with ProcessPoolExecutor(jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
                writer.writerows(pool.map(task, pairs))
    metadata = {
        **env, "jobs": jobs, "repeats": REPEATS, "timeout_s": timeout_s,
        "elapsed_s": time.perf_counter() - started, "peak_memory": "worker RSS (macOS/Linux)",
        "algos": smoke["algos"], "maps": bench.runner_maps(), "seeds": bench.seeds["report"],
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=benchmarks.CONFIG_PATH)
    parser.add_argument("--output", type=Path, default=ROOT / "results/e1.csv")
    parser.add_argument("--timeout-s", type=float, default=90, help="per row including all five calls")
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    print(run(args.config, args.output, timeout_s=args.timeout_s, jobs=args.jobs))


if __name__ == "__main__":
    main()
