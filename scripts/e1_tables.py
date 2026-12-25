"""T32 branch of make_tables: E1 summaries, paired tests and boxplots from CSV only.

Run with python -m scripts.e1_tables --input results/e1.csv --output-dir results/e1
"""

import argparse
from collections import defaultdict
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.patches import Patch

from src.stats import compare_pairs, load_results, pairwise_to_csv, summarize_runs, summary_to_csv
from src.stats.pipeline import _valid_metric_value

# Labels and display units only. Machine-readable tables keep the CSV units.
METRICS = {
    "coverage": ("Coverage (%)", 100),
    "length": ("Độ dài (bước)", 1),
    "turns": ("Số lần quay", 1),
    "overlap": ("Overlap (%)", 100),
    "runtime_s": ("Thời gian lập kế hoạch (ms)", 1000),
}
PLANNERS = {
    "stc": ("STC", "#2874a6"),
    "wavefront": ("Wavefront B", "#008676"),
    "bastar": ("BA*", "#d97706"),
    "boustrophedon": ("Boustrophedon", "#9561b1"),
    "greedy_nearest": ("Greedy nearest", "#64748b"),
}


def prepare(rows):
    if not rows:
        raise ValueError("empty E1 CSV")
    fields = set(rows[0])
    for row in rows:
        if row["algo"] not in PLANNERS:
            raise ValueError(f"unknown E1 planner: {row['algo']}")
        right = _valid_metric_value(row, "turns90", fields)
        reverse = _valid_metric_value(row, "turns180", fields)
        row["turns"] = "" if right is None or reverse is None else right + reverse
    return rows


def samples(rows, metric):
    groups = {}
    fields = set(rows[0])
    for row in rows:
        key = row["family"], row["resolution"]
        values = groups.setdefault(key, defaultdict(list))[row["algo"]]
        value = _valid_metric_value(row, metric, fields)
        if value is not None:
            values.append(value * METRICS[metric][1])
    return groups


def boxplots(rows, metric, path):
    groups = samples(rows, metric)
    algos = [a for a in PLANNERS if any(a in group for group in groups.values())]
    # Keep each family on one line, including the empty room-128 slot.
    sides = sorted({int(name.rsplit("-", 1)[1]) for name, _ in groups})
    families = list(dict.fromkeys(name.rsplit("-", 1)[0] for name, _ in groups))
    columns, lines = len(sides), len(families)
    fig = Figure(figsize=(13, 1.6 + lines * 2.6))
    axes = fig.subplots(lines, columns, squeeze=False).ravel()
    fig.subplots_adjust(top=1 - 1.4 / fig.get_figheight(), bottom=0.55 / fig.get_figheight(),
                        hspace=0.65, wspace=0.27, left=0.07, right=0.98)
    fig.suptitle("E1   /   " + METRICS[metric][0], y=1 - 0.12 / fig.get_figheight(),
                 weight="bold", fontsize=17, color="#15324b")
    handles = [Patch(color=PLANNERS[a][1], label=PLANNERS[a][0]) for a in algos]
    fig.legend(handles=handles, loc="upper center", ncol=len(handles), frameon=False,
               bbox_to_anchor=(0.5, 1 - 0.48 / fig.get_figheight()))
    for ax in axes:
        ax.set_visible(False)
    for (family, factor), group in groups.items():
        name, side = family.rsplit("-", 1)
        ax = axes[families.index(name) * columns + sides.index(int(side))]
        if ax.get_visible():
            raise ValueError(f"multiple factors for {family}")
        ax.set_visible(True)
        ax.set_title(f"{family}   ·   f = {factor}", loc="left", fontsize=11, weight="bold")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce4e9", linewidth=0.7)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#cbd5e1")
        for pos, algo in enumerate(algos, 1):
            values = group[algo]
            if values:
                color = PLANNERS[algo][1]
                ax.boxplot(values, positions=[pos], widths=0.55, patch_artist=True,
                           boxprops={"facecolor": color, "edgecolor": color, "alpha": 0.78},
                           medianprops={"color": "#162c40", "linewidth": 1.7},
                           flierprops={"markersize": 3, "markeredgecolor": color})
        if metric == "coverage":
            ax.set_ylim(-4, 104)
        elif metric == "runtime_s":
            ax.set_yscale("symlog", linthresh=0.01)
        ax.set_xlim(0.5, len(algos) + 0.5)
        ax.set_xticks(range(1, len(algos) + 1), [f"n={len(group[a])}" for a in algos])
        ax.tick_params(length=0, labelsize=9)
        for tick, algo in zip(ax.get_xticklabels(), algos):
            tick.set_color(PLANNERS[algo][1])
    note = "n = số mẫu hợp lệ có giá trị đo  ·  f = hệ số hạ độ phân giải"
    if metric == "runtime_s":
        note += "  ·  Trục tung tuyến tính đến 0,01 ms, sau đó theo log"
    fig.text(0.5, 0.1 / fig.get_figheight(), note, ha="center", fontsize=10)
    fig.savefig(path, dpi=150)


def markdown(summary):
    groups = defaultdict(dict)
    for stat in summary:
        groups[stat.group, stat.algo][stat.metric] = stat
    lines = ["# E1 — Trung vị (IQR)", "",
             "IQR = Q3 − Q1. Cột n ghi số mẫu theo thứ tự các metric khi chúng khác nhau.",
             "Cột cuối đếm riêng path sai, lỗi và timeout. Đuôi tên họ là cạnh đầu ra.", "",
             "| Cấu hình | f | Planner | n | " + " | ".join(label for label, _ in METRICS.values())
             + " | Sai / lỗi / timeout |", "|---|---:|---|---:|" + "---:|" * 6]
    order = list(dict.fromkeys(group for group, _ in groups))
    for group, algo in sorted(groups, key=lambda k: order.index(k[0])):
        stats = groups[group, algo]
        config = dict(group)
        counts = [str(stats[m].n) for m in METRICS]
        n = counts[0] if len(set(counts)) == 1 else "/".join(counts)
        cells = [config["family"], config["resolution"], PLANNERS[algo][0], n]
        for metric, (_, scale) in METRICS.items():
            s = stats[metric]
            cells.append("—" if not s.n else f"{s.median * scale:.7g} ({s.iqr * scale:.7g})")
        s = stats["coverage"]
        cells.append(f"{s.n_invalid} / {s.n_error} / {s.n_timeout}")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def write_report(source, output):
    rows = prepare(load_results(source))
    summary = summarize_runs(rows, metrics=tuple(METRICS))
    pairs = compare_pairs(rows, metrics=tuple(METRICS))
    output.mkdir(parents=True, exist_ok=True)
    summary_to_csv(summary, output / "summary.csv")
    pairwise_to_csv(pairs, output / "pairwise.csv")
    (output / "summary.md").write_text(markdown(summary), encoding="utf-8")
    for metric in METRICS:
        boxplots(rows, metric, output / f"{metric}.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("results/e1.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/e1"))
    args = parser.parse_args()
    write_report(args.input, args.output_dir)
