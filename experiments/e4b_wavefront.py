"""E4b: Wavefront ablation over tie-break, goal and stuck policy (A vs B).

Run from the repo root::

    python -m experiments.e4b_wavefront --split report

Every combination of ``tie_break`` x ``goal`` x ``policy`` runs on the same grid,
start and seed of each instance in ``configs/benchmarks.yaml`` (direction stays
``high``, the variant fixed in docs/notes_wavefront.md). Only the call to
``wavefront`` is timed. Wavefront has a step fuse, so it cannot hang: a crash
becomes an ``error`` row with blank metrics and the batch continues.

The second CSV holds a paired Wilcoxon signed-rank test, policy A against B, on
the same instance (family, output, seed) and the same tie-break and goal. Pairs
where either run is invalid or failed are dropped from the metric comparison and
counted in ``n_invalid`` / ``n_error``. p-values get one Holm correction over the
whole table. (Switch to ``src.stats`` once that pipeline is merged.)

The third CSV compares variants inside policy B only, where every run covers the
whole component: tie-break against tie-break (goal fixed) and goal against goal
(tie-break fixed), on overlap, 90-degree turns, length and k. Same pairing and one Holm
correction over that table. A vs B says little because A stops at the first stuck
cell; these tests are the ones that rank the variants.
"""

import argparse
import csv
import math
import time
from itertools import combinations, product
from pathlib import Path
from statistics import median

import numpy as np
from scipy import stats

from experiments import benchmarks
from src.algos.wavefront import wavefront
from src.eval import evaluate

TIE_BREAKS = ("fixed", "keep_heading", "random")
GOALS = ("start", "farthest")
POLICIES = ("A", "B")
METRICS = ("coverage", "overlap", "turns", "length", "k")
# Ratios such as overlap differ by float noise where the underlying counts tie.
RANK_DECIMALS = 12
B_METRICS = ("overlap", "turns90", "length", "k")
VARIANT_COLUMNS = (
    "family", "output", "factor", "level_a", "level_b", "fixed_other", "metric", "n_pairs", "n_invalid",
    "n_error", "median_a", "median_b", "median_diff_a_minus_b", "statistic", "p_value", "p_holm",
)
RUN_COLUMNS = (
    "family", "output", "seed", "start", "tie_break", "goal", "policy", "valid", "coverage",
    "length", "turns90", "turns180", "turns", "overlap", "k", "nodes", "fuse_blown", "runtime_s", "error",
)
TEST_COLUMNS = (
    "family", "output", "tie_break", "goal", "metric", "n_pairs", "n_invalid", "n_error",
    "median_A", "median_B", "median_diff_A_minus_B", "statistic", "p_value", "p_holm",
)


def run_all(bench: benchmarks.Benchmarks, split: str, outputs=None, max_seeds=None) -> list[dict]:
    """Run every combination on every instance of ``split``. Order: family, output, seed, combo."""
    seeds = bench.seeds[split][:max_seeds]
    rows = []
    for family, output in bench.configs():
        if outputs is not None and output not in outputs:
            continue
        for seed in seeds:
            rows += _run_seed(family, output, seed)
    return rows


def _run_seed(family, output: int, seed: int) -> list[dict]:
    combos = list(product(TIE_BREAKS, GOALS, POLICIES))
    try:
        instance = benchmarks.make_instance(family, output, seed)
    except (ValueError, OSError) as exc:  # one unbuildable instance must not stop the batch
        error = f"{type(exc).__name__}: {exc}"
        return [{"family": family.name, "output": output, "seed": seed, "start": "",
                 "tie_break": tie, "goal": goal, "policy": policy, "error": error}
                for tie, goal, policy in combos]
    return [_run_once(instance, *combo) for combo in combos]


def _run_once(instance, tie_break: str, goal: str, policy: str) -> dict:
    row = {"family": instance.family, "output": instance.output, "seed": instance.seed,
           "start": f"{instance.start[0]}:{instance.start[1]}",
           "tie_break": tie_break, "goal": goal, "policy": policy}
    try:
        grid = instance.grid.copy()
        started = time.perf_counter()
        result = wavefront(grid, instance.start, instance.seed,
                           tie_break=tie_break, goal=goal, policy=policy)
        runtime = time.perf_counter() - started
        metrics = evaluate(instance.grid, instance.start, result.path)
    except Exception as exc:  # keep the batch going; the row records the failure
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row
    row.update(valid=metrics["valid"], runtime_s=runtime, k=result.stuck_count, nodes=result.nodes,
               fuse_blown=result.fuse_blown)
    if metrics["valid"]:
        row.update({key: metrics[key] for key in ("coverage", "length", "turns90", "turns180", "overlap")})
        row["turns"] = metrics["turns90"] + metrics["turns180"]
    return row


def paired_tests(rows: list[dict]) -> list[dict]:
    """Wilcoxon A vs B per (family, output, tie_break, goal, metric), Holm-adjusted over all rows."""
    by_key = {(r["family"], r["output"], r["seed"], r["tie_break"], r["goal"], r["policy"]): r for r in rows}
    groups = sorted({(r["family"], r["output"], r["tie_break"], r["goal"]) for r in rows},
                    key=lambda g: (g[0], g[1], TIE_BREAKS.index(g[2]), GOALS.index(g[3])))
    out = []
    for family, output, tie_break, goal in groups:
        seeds = sorted({r["seed"] for r in rows if (r["family"], r["output"]) == (family, output)})
        pairs = [(by_key.get((family, output, s, tie_break, goal, "A")), by_key.get((family, output, s, tie_break, goal, "B")))
                 for s in seeds]
        for metric in METRICS:
            out.append({"family": family, "output": output, "tie_break": tie_break, "goal": goal,
                        "metric": metric, **_test_metric(pairs, metric)})
    for row, adjusted in zip(out, holm([row["p_value"] for row in out])):
        row["p_holm"] = adjusted
    return out


def variant_tests(rows: list[dict]) -> list[dict]:
    """Paired Wilcoxon between variants of policy B, Holm-adjusted over the whole table."""
    by_key = {(r["family"], r["output"], r["seed"], r["tie_break"], r["goal"]): r for r in rows if r["policy"] == "B"}
    comparisons = [("tie_break", a, b, "goal", goal) for a, b in combinations(TIE_BREAKS, 2) for goal in GOALS]
    comparisons += [("goal", "farthest", "start", "tie_break", tie) for tie in TIE_BREAKS]
    out = []
    for family, output in sorted({(r["family"], r["output"]) for r in rows}):
        seeds = sorted({r["seed"] for r in rows if (r["family"], r["output"]) == (family, output)})
        for factor, a, b, other, other_value in comparisons:
            pairs = [(by_key.get(_variant_key(family, output, s, factor, a, other, other_value)),
                      by_key.get(_variant_key(family, output, s, factor, b, other, other_value))) for s in seeds]
            out += [{"family": family, "output": output, "factor": factor, "level_a": a, "level_b": b,
                     "fixed_other": f"{other}={other_value}", "metric": metric, **_variant_stats(pairs, metric)}
                    for metric in B_METRICS]
    for row, adjusted in zip(out, holm([row["p_value"] for row in out])):
        row["p_holm"] = adjusted
    return out


def _variant_key(family, output, seed, factor, level, other, other_value):
    values = {factor: level, other: other_value}
    return (family, output, seed, values["tie_break"], values["goal"])


def _variant_stats(pairs, metric: str) -> dict:
    stats_row = _test_metric(pairs, metric)
    renamed = {"median_A": "median_a", "median_B": "median_b", "median_diff_A_minus_B": "median_diff_a_minus_b"}
    return {renamed.get(key, key): value for key, value in stats_row.items()}


def _test_metric(pairs, metric: str) -> dict:
    errors = sum(1 for a, b in pairs if a is None or b is None or a.get("error") or b.get("error"))
    usable = [(a, b) for a, b in pairs if a and b and not a.get("error") and not b.get("error")]
    valid = [(a, b) for a, b in usable if a["valid"] and b["valid"]]
    left = [float(a[metric]) for a, _ in valid]
    right = [float(b[metric]) for _, b in valid]
    result = {"n_pairs": len(valid), "n_invalid": len(usable) - len(valid), "n_error": errors,
              "statistic": None, "p_value": None}
    if not valid:
        return result
    diffs = [x - y for x, y in zip(left, right)]
    result.update(median_A=median(left), median_B=median(right), median_diff_A_minus_B=median(diffs))
    ranked = np.round(diffs, decimals=RANK_DECIMALS)
    if np.any(ranked != 0):
        outcome = stats.wilcoxon(ranked, zero_method="wilcox")
        result.update(statistic=float(outcome.statistic), p_value=float(outcome.pvalue))
    return result


def holm(p_values: list) -> list:
    """Holm step-down adjustment. ``None`` entries stay ``None`` and are not counted."""
    indexed = sorted((p, i) for i, p in enumerate(p_values) if p is not None and not math.isnan(p))
    adjusted = [None] * len(p_values)
    running = 0.0
    for rank, (p, index) in enumerate(indexed):
        running = max(running, min(1.0, (len(indexed) - rank) * p))
        adjusted[index] = running
    return adjusted


def write_csv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, restval="")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _cell(value) for key, value in row.items()})


def _cell(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, float):
        return format(value, ".17g")
    return str(value)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E4b Wavefront ablation.")
    parser.add_argument("--split", choices=benchmarks.SPLITS, default="report")
    parser.add_argument("--outputs", type=int, nargs="+", help="only these output sides")
    parser.add_argument("--max-seeds", type=int, help="only the first N seeds of the split")
    parser.add_argument("--output", type=Path, default=Path("results/e4b_wavefront.csv"))
    parser.add_argument("--tests-output", type=Path, default=Path("results/e4b_wavefront_tests.csv"))
    parser.add_argument("--variants-output", type=Path, default=Path("results/e4b_variant_tests.csv"))
    args = parser.parse_args(argv)
    rows = run_all(benchmarks.load(), args.split, args.outputs, args.max_seeds)
    write_csv(args.output, RUN_COLUMNS, rows)
    write_csv(args.tests_output, TEST_COLUMNS, paired_tests(rows))
    write_csv(args.variants_output, VARIANT_COLUMNS, variant_tests(rows))
    print(args.variants_output)
    print(args.output)
    print(args.tests_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
