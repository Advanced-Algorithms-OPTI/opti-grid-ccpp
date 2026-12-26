"""Rebuild the report's E1 tables and paired boxplots from the archived runs."""

from collections import Counter
from itertools import combinations
from pathlib import Path

from matplotlib.figure import Figure

from experiments import benchmarks
from scripts.e1_tables import METRICS, PLANNERS, prepare
from src.stats import compare_pairs, load_results, summarize_runs

REPORT = Path("report/Grid-based CCPP")
RANDOM = ("random10-128", "random20-128", "random30-128")
COMPARISONS = [("maze-128", "length"), ("maze-128", "turns"), *((f, "turns") for f in RANDOM)]


def number(value, digits=2):
    return f"{value:.{digits}f}".rstrip("0").rstrip(".").replace(".", ",")


def summary_lines(summary, families):
    stats = {(s.group_dict()["family"], s.algo, s.metric): s for s in summary}
    for i, family in enumerate(families):
        if i:
            yield r"\midrule"
        for j, (algo, (label, _)) in enumerate(PLANNERS.items()):
            cells = [family if j == 0 else "", label]
            for metric, (_, scale) in METRICS.items():
                s = stats[family, algo, metric]
                digits = 4 if metric == "runtime_s" else 2
                cells.append(f"{number(s.median * scale, digits)} ({number(s.iqr * scale, digits)})")
            yield " & ".join(cells) + r" \\"


def paired_lines(pairs):
    tests = {(p.group_dict()["family"], p.metric): p for p in pairs
             if p.algo_a == "wavefront" and p.algo_b == "bastar"}
    for family, metric in COMPARISONS:
        p = tests[family, metric]
        prob = number(p.p_holm, 3)
        if p.p_holm < 0.001:
            base, exponent = f"{p.p_holm:.2e}".split("e")
            prob = rf"{number(float(base))}\times 10^{{{int(exponent)}}}"
        symbol = "L" if metric == "length" else r"T_\Sigma"
        cells = [family, f"${symbol}$", number(p.median_a), number(p.median_b),
                 number(p.median_diff), prob, number(p.rank_biserial, 3)]
        yield " & ".join(cells[:2] + ["$" + v.replace(",", "{,}") + "$" for v in cells[2:]]) + r" \\"


def plot_turns(rows, path):
    turns = {(r["family"], r["algo"], r["seed"]): r["turns"] for r in rows}
    fig = Figure(figsize=(7.2, 2.55), layout="constrained")
    ax = fig.subplots()
    ax.axhline(0, linestyle="--", color="#526477", linewidth=1)
    for i, family in enumerate(RANDOM):
        seeds = [r["seed"] for r in rows if r["family"] == family and r["algo"] == "wavefront"]
        values = [turns[family, "wavefront", s] - turns[family, "bastar", s] for s in seeds]
        ax.boxplot(values, positions=[i], widths=0.42, patch_artist=True,
                   boxprops={"facecolor": "#a4d9d1", "edgecolor": "#00685d"},
                   medianprops={"color": "#112f4a", "linewidth": 2},
                   flierprops={"markeredgecolor": "#00685d", "markersize": 4})
    ax.set_xticks(range(3), ["10%", "20%", "30%"])
    ax.set_xlabel("Mật độ vật cản")
    ax.set_ylabel("Chênh lệch lượt quay")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="y", color="#e2e8ed")
    ax.set_axisbelow(True)
    fig.savefig(path, dpi=240)


def write_report(source, output):
    rows = prepare(load_results(source))
    bench = benchmarks.load()
    # The accompanying text assumes this complete, balanced experiment.
    configs = [(m["family"], str(m["resolution"])) for m in bench.runner_maps()]
    expected = Counter((f, factor, str(s), a) for f, factor in configs
                       for s in bench.seeds["report"] for a in PLANNERS)
    actual = Counter((r["family"], r["resolution"], r["seed"], r["algo"]) for r in rows)
    if actual != expected:
        raise ValueError("E1 report requires one run per configuration, report seed and planner")
    summary = summarize_runs(rows, metrics=tuple(METRICS))
    if any(s.n != 30 for s in summary):
        raise ValueError("E1 report assumes 30 valid observations per metric")
    # Keep all ten pairs for Holm, including those not printed in the report.
    pairs = compare_pairs(rows, metrics=tuple(METRICS), pairs=list(combinations(PLANNERS, 2)))
    families = [f for f, _ in configs]
    tables = {
        "e1_maps": summary_lines(summary, ["room-32", "maze-128"]),
        "e1_pairs": paired_lines(pairs),
        "e1_first": summary_lines(summary, families[:7]),
        "e1_second": summary_lines(summary, families[7:]),
    }
    folder = output / "generated"
    folder.mkdir(parents=True, exist_ok=True)
    for name, lines in tables.items():
        (folder / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot_turns(rows, folder / "e1_turns.png")


if __name__ == "__main__":
    write_report(Path("results/e1.csv"), REPORT)
