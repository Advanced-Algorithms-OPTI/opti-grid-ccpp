"""T36: split Wavefront time into the initial BFS fields and the stuck escapes, and count ``k``.

Run from the repo root::

    python -m experiments.profile_wavefront --outputs 64 128 --repeats 5

Per map it picks, among the tuning seeds only (the report seeds stay untouched),
the instance whose start lies in the largest component. Policy A never escapes,
so its escape time is 0 by construction. Medians over ``--repeats`` runs of the
same instance go to stdout as a Markdown table; every run goes to the CSV.
"""

import argparse
import time
from pathlib import Path
from statistics import median

from experiments import benchmarks
from experiments.e4b_wavefront import write_csv
from src.algos.wavefront import wavefront
from src.eval import evaluate
from src.grid.maps import component_mask

COLUMNS = (
    "family", "output", "policy", "repeat", "seed", "cells", "k", "nodes",
    "field_time_s", "escape_time_s", "total_time_s", "length", "coverage",
)
FAMILIES = ("room", "maze")


def profile(bench: benchmarks.Benchmarks, outputs, repeats: int, families=FAMILIES) -> list[dict]:
    rows = []
    for family in (f for f in bench.families if f.name in families):
        for output in (o for o in outputs if o in bench.outputs_of(family)):
            instance = _largest_component_instance(family, output, bench.seeds["tuning"])
            for policy in ("A", "B"):
                for repeat in range(repeats):
                    rows.append(_profile_once(instance, policy, repeat))
    return rows


def _largest_component_instance(family, output: int, seeds):
    instances = [benchmarks.make_instance(family, output, seed) for seed in seeds]
    return max(instances, key=lambda i: int(component_mask(i.grid, i.start).sum()))


def _profile_once(instance, policy: str, repeat: int) -> dict:
    grid = instance.grid.copy()
    started = time.perf_counter()
    result = wavefront(grid, instance.start, instance.seed, policy=policy)
    total = time.perf_counter() - started
    metrics = evaluate(instance.grid, instance.start, result.path)
    cells = int(component_mask(instance.grid, instance.start).sum())
    return {"family": instance.family, "output": instance.output, "policy": policy, "repeat": repeat,
            "seed": instance.seed, "cells": cells, "k": result.stuck_count, "nodes": result.nodes,
            "field_time_s": result.field_time_s, "escape_time_s": result.escape_time_s,
            "total_time_s": total, "length": metrics["length"], "coverage": metrics["coverage"]}


def summarize(rows: list[dict]) -> str:
    """Markdown table of medians, one line per (family, output, policy)."""
    head = "| family | output | policy | cells | k | field_ms | escape_ms | total_ms | length | coverage |\n"
    head += "|---|---|---|---|---|---|---|---|---|---|\n"
    keys = sorted({(r["family"], r["output"], r["policy"]) for r in rows},
                  key=lambda k: (k[0] != "room", k[1], k[2]))
    lines = []
    for family, output, policy in keys:
        group = [r for r in rows if (r["family"], r["output"], r["policy"]) == (family, output, policy)]
        ms = lambda col: median(r[col] for r in group) * 1000
        lines.append(f"| {family} | {output} | {policy} | {group[0]['cells']} | {group[0]['k']} | "
                     f"{ms('field_time_s'):.1f} | {ms('escape_time_s'):.1f} | {ms('total_time_s'):.1f} | "
                     f"{group[0]['length']} | {group[0]['coverage']:.3f} |")
    return head + "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Profile Wavefront.")
    parser.add_argument("--outputs", type=int, nargs="+", default=[64, 128])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, default=Path("results/profile_wavefront.csv"))
    args = parser.parse_args(argv)
    bench = benchmarks.load()
    rows = profile(bench, args.outputs, args.repeats)
    write_csv(args.output, COLUMNS, rows)
    print(summarize(rows))
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
