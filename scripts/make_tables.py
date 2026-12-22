"""Generate summary (median, IQR) and paired Wilcoxon/Holm tables from runner CSV.

Default pairing uses ``(family, resolution, seed)``. Because runner CSVs do not
store grid dimensions, configs with multiple map sizes at the same ``resolution``
must encode the size in ``family`` (e.g. ``maze_64``) so instance IDs stay unique.

Run from the repository root with::

    python scripts/make_tables.py --input results/smoke.csv --output-dir report/tables
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.stats import VALID_FORMATS, VALID_HOLM_SCOPES, write_tables


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compute median/IQR and paired Wilcoxon + Holm tables from runner CSV."
    )
    parser.add_argument("--input", required=True, type=Path, help="Input runner CSV file.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("report/tables"),
        help="Directory where CSV/Markdown tables will be written.",
    )
    parser.add_argument(
        "--format",
        choices=sorted(VALID_FORMATS),
        default="both",
        help="Output format: csv, markdown, or both (default: both).",
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=None,
        help="Optional list of metric columns to summarize and compare.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance level for Holm-adjusted p-values (default: 0.05).",
    )
    parser.add_argument(
        "--alternative",
        choices=("two-sided", "greater", "less"),
        default="two-sided",
        help="Wilcoxon signed-rank alternative hypothesis (default: two-sided).",
    )
    parser.add_argument(
        "--holm-scope",
        choices=sorted(VALID_HOLM_SCOPES),
        default="per_config_metric",
        help="Holm-Bonferroni family scope (default: per_config_metric).",
    )
    parser.add_argument(
        "--group-cols",
        nargs="+",
        default=None,
        help="Configuration grouping columns (default: family/map and resolution).",
    )
    parser.add_argument(
        "--instance-cols",
        nargs="+",
        default=None,
        help="Instance ID columns for pairing (default: family/map, resolution, seed).",
    )
    parser.add_argument(
        "--prefix",
        default="",
        help="Optional filename prefix for output tables.",
    )
    args = parser.parse_args(argv)

    try:
        written = write_tables(
            args.input,
            args.output_dir,
            metrics=args.metrics,
            fmt=args.format,
            alpha=args.alpha,
            alternative=args.alternative,
            holm_scope=args.holm_scope,
            group_cols=args.group_cols,
            instance_cols=args.instance_cols,
            prefix=args.prefix,
        )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    for path in written.values():
        print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
